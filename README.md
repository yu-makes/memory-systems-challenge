# Memory Systems Challenge — memeval entry

![bounty](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7.svg)
![rank](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/yu-makes/memory-systems-challenge/rank.svg)
![reward](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/yu-makes/memory-systems-challenge/reward.svg)

Entry for the make.fun bounty **"Memory Systems Challenge: Beat the Baselines on memeval"**:
https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7

## What it is

A memory-retrieval program for episodic belief stores (the PMB — persistent
memory base — event format used by the memeval suite). For each case the
program reads one JSON input from `/input` — a list of belief events plus a
retrieval request (query, user, scope, top-k budget) — and writes a ranked
JSON array of event ids to `/output`. Returning an empty array is a
first-class answer: it is the correct response whenever no retrievable
belief speaks to the query.

The whole system is `main.py`: Python 3 standard library only, no network,
no state between cases, fully deterministic (the grader runs every case
twice and requires byte-identical output).

## How it works

1. **Eligibility gate.** Retrieval only ever serves *current, retrievable*
   beliefs. An event is eligible only when it belongs to the requesting
   user, is not superseded or archived, has no successor pointer and no
   resolution timestamp, is not an open question, is not pinned, is not a
   universal (`user:universal`) preference, and intersects the requested
   scope when both sides declare scopes. Everything else is served through
   its own tier and is never cited as evidence.
2. **Field-weighted BM25.** Eligible events are scored with BM25 over
   content (weight 1), canonical name (weight 3) and aliases (weight 3),
   with light suffix stemming so inflections meet.
3. **Typo tolerance.** A query token with no exact vocabulary match is
   expanded to edit-distance-1 vocabulary forms at reduced weight, so a
   misspelled name still finds its belief.
4. **Mention bonus.** When the query names an event — by canonical name, a
   single-token alias, a full multi-word alias phrase, or a typo of a name
   that differs by an insertion, deletion or transposition — that event
   gets a fixed boost. A one-letter *substitution* never counts as a name
   mention, which keeps look-alike names (a different library, a different
   tool) from being treated as the same subject.
5. **Supersession hand-off.** A superseded belief lends most of its score
   to its eligible successor, so a query phrased in the old vocabulary
   still surfaces the current belief.
6. **Relation boost.** Events named as participants of a scored event get
   a fraction of its score, which pulls in the other end of a relation.
7. **Abstention.** The system answers only when the evidence is real: the
   top event must be named by the query with a solid score, or clear a
   higher unnamed bar. Otherwise it returns `[]` — the correct answer for
   queries whose subject lives only in tiers retrieval never serves.

## Local results

On the 77 public development cases shipped with the competition kit
(2 points per case, pass = at least one gold id returned, or exactly `[]`
when the gold set is empty):

| system | cases passed | dev points |
| --- | --- | --- |
| this entry | 75 / 77 | 150 / 154 |
| plain BM25 (all events, always answers) | 37 / 77 | 74 / 154 |
| null (always `[]`) | 33 / 77 | 66 / 154 |
| recent (10 newest events) | 11 / 77 | 22 / 154 |

The two remaining dev failures are a deliberately adversarial boundary
case and one purely semantic case with no lexical overlap; both were left
alone rather than contorting the ranking around them. Worst-case runtime
on the dev set is ~0.2 s per case against a 0.9 s cap, and two full runs
under different hash seeds produce byte-identical output.

## Files

- `main.py` — the entry (the entire system)
- `LICENSE` — MIT
- `.makefun/owner.json` — payout wallet for make.fun

## License

MIT — see `LICENSE`.
