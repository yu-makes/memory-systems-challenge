"""Memory retrieval system for the memeval file-in/file-out protocol.

Reads the single case in /input/<id>.in, ranks the case's memory events as
evidence for the request's query, and writes the ranked event ids (best
first, at most top_k) as a JSON array to /output/<id>.out. An empty array
means "no event supports the query".

Method, in short:
  1. Eligibility gate. Only events that could ever be evidence are ranked:
     the asking user's own events that are active (not superseded, not
     resolved, not archived), are not pinned, are not open questions, are
     not universal-scope, and share a scope domain with the query (an
     event with no scope is in every scope).
  2. Field-weighted BM25 over the eligible events, with the canonical name
     and aliases weighted above the content, light stemming, and a fuzzy
     fallback for query tokens that match nothing exactly.
  3. A mention bonus when the query names an event's canonical name or one
     of its aliases, a one-hop boost across `participants` links, and a
     supersession hand-off: a strong match on a superseded event lends its
     score to its eligible successor.
  4. Abstention. When nothing eligible matches the query well enough, the
     answer is the empty result rather than a guess.

Standard library only, deterministic, no network.
"""

import json
import math
import os
import re
import sys

INPUT_DIR = "/input"
OUTPUT_DIR = "/output"

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with",
    "without", "is", "are", "was", "were", "be", "been", "do", "does", "did",
    "how", "what", "when", "where", "which", "who", "whom", "why", "should",
    "would", "could", "can", "i", "we", "you", "my", "our", "your", "me",
    "us", "it", "its", "this", "that", "these", "those", "there", "here",
    "if", "than", "then", "so", "such", "as", "at", "by", "from", "into",
    "about", "over", "any", "some", "not", "no", "yes", "ok", "get", "got",
    "way", "ways", "good", "best", "right", "really", "just", "like",
}

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokens(text):
    """Lowercase word tokens of a text."""
    if not text:
        return []
    return TOKEN_RE.findall(text.lower())


def stem(token):
    """One conservative stemmed form of a token (or the token itself)."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("es") and not token.endswith("ss"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def forms(token):
    """The set of matchable forms of a token: itself plus its stem."""
    return {token, stem(token)}


def edit_distance(a, b, limit):
    """Damerau-Levenshtein distance (adjacent transposition costs 1),
    with an early cut-off at `limit`."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    la, lb = len(a), len(b)
    prev2 = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        best = cur[0]
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if (prev2 is not None and j > 1 and a[i - 1] == b[j - 2]
                    and a[i - 2] == b[j - 1]):
                v = min(v, prev2[j - 2] + 1)
            cur[j] = v
            if v < best:
                best = v
        if best > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[lb]


def eligible(event, request):
    """Whether an event could be evidence for this request at all."""
    if event.get("owner") != request.get("user"):
        return False
    attrs = event.get("attributes") or {}
    if attrs.get("epistemic_status") in ("superseded", "archived"):
        return False
    if attrs.get("superseded_by"):
        return False
    if attrs.get("resolved_at"):
        return False
    if attrs.get("type") == "open_question":
        return False
    if attrs.get("pinned"):
        return False
    scopes = attrs.get("scope") or []
    if "user:universal" in scopes:
        return False
    query_scopes = request.get("scope") or []
    if query_scopes and scopes and not (set(scopes) & set(query_scopes)):
        return False
    return True


class Doc:
    """One event prepared for scoring."""

    __slots__ = ("event", "tf", "length", "name_forms", "mention_forms",
                 "alias_phrases", "name_phrases", "vocab")

    def __init__(self, event):
        self.event = event
        attrs = event.get("attributes") or {}
        tf = {}

        def add(text, weight):
            for tok in tokens(text):
                for form in sorted(forms(tok)):
                    tf[form] = tf.get(form, 0.0) + weight

        add(event.get("content") or "", 1.0)
        name = attrs.get("canonical_name") or ""
        add(name.replace("_", " "), 3.0)
        aliases = attrs.get("aliases") or []
        for alias in aliases:
            add(alias, 3.0)
        self.tf = tf
        self.length = max(1.0, sum(tf.values()))
        self.vocab = set(tf)
        self.name_forms = set()
        for tok in tokens(name.replace("_", " ")):
            self.name_forms |= forms(tok)
        for alias in aliases:
            for tok in tokens(alias):
                self.name_forms |= forms(tok)
        # Mention forms: every canonical-name token, plus an alias only
        # when the alias is a single token (one word of a multi-word alias
        # does not name the event).
        self.mention_forms = set()
        for tok in tokens(name.replace("_", " ")):
            self.mention_forms |= forms(tok)
        for alias in aliases:
            atoks = tokens(alias)
            if len(atoks) == 1:
                self.mention_forms |= forms(atoks[0])
        self.alias_phrases = [tokens(a) for a in aliases if tokens(a)]
        self.name_phrases = [tokens(name.replace("_", " "))]


def phrase_in_query(phrase, query_tokens):
    """Whether a token phrase appears as a run inside the query tokens."""
    n = len(phrase)
    if n == 0 or n > len(query_tokens):
        return False
    return any(query_tokens[i:i + n] == phrase for i in range(len(query_tokens) - n + 1))


def rank(case):
    """Return the ranked list of evidence event ids for one case."""
    events = case.get("events") or []
    request = case.get("request") or {}
    query = (request.get("query") or "").strip()
    top_k = 10
    budget = request.get("budget") or {}
    if isinstance(budget.get("top_k"), int) and budget["top_k"] > 0:
        top_k = budget["top_k"]
    if not query:
        return []
    query_tokens = tokens(query)
    query_terms = []
    seen = set()
    for tok in query_tokens:
        if tok in STOPWORDS:
            continue
        for form in sorted(forms(tok)):
            if form not in seen:
                seen.add(form)
                query_terms.append((tok, form))
    if not query_terms:
        return []

    docs = [Doc(e) for e in events if eligible(e, request)]
    if not docs:
        return []
    by_id = {d.event["id"]: d for d in docs}
    n_docs = len(docs)
    avg_len = sum(d.length for d in docs) / n_docs

    # Document frequency over the eligible corpus, per query form.
    df = {}
    for _, form in query_terms:
        df[form] = sum(1 for d in docs if form in d.vocab)

    # Fuzzy fallback: a query token matching nothing exactly borrows the
    # closest vocabulary forms at a discount.
    vocab = set()
    for d in docs:
        vocab |= d.vocab
    fuzzy = {}  # original token -> list of (form, weight)
    raw_tokens = {tok for tok, _ in query_terms}
    for tok in sorted(raw_tokens):
        if any(form in vocab for form in forms(tok)):
            continue
        close = []
        for cand in sorted(vocab):
            if len(cand) < 4:
                continue
            if edit_distance(tok, cand, 1) <= 1:
                close.append((cand, 0.5))
        if close:
            fuzzy[tok] = close

    def soft_edit(a, b):
        """Whether a and b are one insertion, deletion or adjacent
        transposition apart (i.e. one is a typo of the other, not a
        different word one substitution away)."""
        if a == b:
            return True
        if abs(len(a) - len(b)) == 1:
            longer, shorter = (a, b) if len(a) > len(b) else (b, a)
            i = 0
            while i < len(shorter) and longer[i] == shorter[i]:
                i += 1
            return longer[i + 1:] == shorter[i:]
        if len(a) == len(b):
            diff = [i for i in range(len(a)) if a[i] != b[i]]
            return (len(diff) == 2 and diff[1] == diff[0] + 1
                    and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]])
        return False

    k1, b = 1.2, 0.75

    def bm25(doc, extra_terms):
        score = 0.0
        for form, weight in extra_terms:
            f = doc.tf.get(form)
            if not f:
                continue
            dfi = df.get(form)
            if dfi is None:
                dfi = sum(1 for d in docs if form in d.vocab)
                df[form] = dfi
            idf = math.log(1.0 + (n_docs - dfi + 0.5) / (dfi + 0.5))
            denom = f + k1 * (1.0 - b + b * doc.length / avg_len)
            score += weight * idf * (f * (k1 + 1.0)) / denom
        return score

    base_terms = [(form, 1.0) for _, form in query_terms]
    scores = {}
    mentioned = {}
    qset = set(query_tokens)
    for d in docs:
        extra = list(base_terms)
        for tok, lst in fuzzy.items():
            extra.extend(lst)
        s = bm25(d, extra)
        # Mention: the query names this event's canonical name or an
        # alias, exactly or one edit away from one (a typo'd name still
        # names the event).
        m = False
        for phrase in d.alias_phrases + d.name_phrases:
            if phrase and phrase_in_query(phrase, query_tokens):
                m = True
                break
        if not m and any(t in d.mention_forms for t in qset):
            m = True
        if not m:
            for tok, lst in fuzzy.items():
                if any(form in d.mention_forms and soft_edit(tok, form)
                       for form, _ in lst):
                    m = True
                    break
        mentioned[d.event["id"]] = m
        if m:
            s += 2.5
        scores[d.event["id"]] = s

    # Supersession hand-off: a superseded event that matches the query
    # lends most of its score to its eligible successor.
    all_docs = {e["id"]: Doc(e) for e in events}
    for e in events:
        attrs = e.get("attributes") or {}
        succ = attrs.get("superseded_by")
        if not succ or succ not in by_id:
            continue
        ghost = all_docs[e["id"]]
        extra = list(base_terms)
        for tok, lst in fuzzy.items():
            extra.extend(lst)
        gs = bm25(ghost, extra)
        if gs > 0:
            scores[succ] = scores.get(succ, 0.0) + 0.8 * gs

    # Relation expansion: one hop across participants links.
    adjacency = {}
    for d in docs:
        attrs = d.event.get("attributes") or {}
        for p in attrs.get("participants") or []:
            if p in by_id and p != d.event["id"]:
                adjacency.setdefault(d.event["id"], set()).add(p)
                adjacency.setdefault(p, set()).add(d.event["id"])
    boosted = dict(scores)
    for eid in sorted(scores):
        s = scores[eid]
        if s <= 0:
            continue
        for nb in sorted(adjacency.get(eid, ())):
            boosted[nb] = boosted.get(nb, 0.0) + 0.3 * s
    scores = boosted

    ranked = sorted(
        (d for d in docs if scores.get(d.event["id"], 0.0) > 0.0),
        key=lambda d: (-scores[d.event["id"]], d.event.get("sequence", 0)),
    )
    if not ranked:
        return []

    # Abstention. A named event (the query uses its canonical name or an
    # alias) is strong evidence on its own; otherwise the best match has
    # to clear a higher bar. Below both, the careful answer is the empty
    # result: the events that speak to the query live in tiers retrieval
    # never serves (pinned, open questions, another domain or user).
    top = ranked[0].event["id"]
    top_score = scores[top]
    if not ((mentioned.get(top) and top_score >= 3.0) or top_score >= 4.5):
        return []
    return [d.event["id"] for d in ranked[:top_k]]


def main():
    names = [n for n in os.listdir(INPUT_DIR) if n.endswith(".in")]
    if not names:
        return 1
    name = sorted(names)[0]
    with open(os.path.join(INPUT_DIR, name), "r", encoding="utf-8") as fh:
        case = json.load(fh)
    answer = rank(case)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_name = name[:-3] + ".out"
    with open(os.path.join(OUTPUT_DIR, out_name), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(answer))
    return 0


if __name__ == "__main__":
    sys.exit(main())
