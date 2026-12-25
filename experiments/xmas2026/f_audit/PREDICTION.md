# Bet F, "The audit budget": prediction, written before any strategy was run

Written 2026-12-25 after looking at file structure and counts only (how many studies were screened, how
many expert studies each run holds, where confidences exist). No audit curve, no strategy, no r2 against
the expert map had been computed by this bet.

## Question
A person will check ~20 of the hundreds of study decisions behind one brain map. Does checking them in the
order (change in the map if this decision were wrong) x (probability it is wrong) recover most of what
checking everything would, and clearly more than "check the low-confidence ones first"?

## Fixed facts found while looking at the files
- The runs record NO confidence for analysis-level (annotation) decisions: every value is null. Only
  study-level (abstract, full-text) confidences exist. So "low confidence first" is the full-text
  confidence of the study, ties broken at random (averaged over tie-breaks).
- Papers excluded at full text have coordinates on file for some (raw tables) and not for others.

## Design
- Runs: `initial` tier, canonical family (cue v1, decision v1, dementia v1, ER v2, exec v1, problem v1,
  social v2, PTSD v1, substance v1). MAIN RESULT. `untuned` tier is the replication.
- Targets: the lab's 35 minus the four in scripts/benchmark_exclusions.py = 31.
- STUDY-LEVEL AUDIT (primary). Queue for a target = every study with a full-text include/exclude decision;
  included studies with no coordinates on file are left out (an extraction failure, not a decision).
  A check sets that study's contribution to this target to what the experts have: matched pipeline
  analyses are kept with the pipeline's coordinates, unmatched pipeline analyses are dropped, and expert
  analyses the pipeline has no match for are added with the expert's coordinates.
- ANALYSIS-LEVEL AUDIT (secondary). Queue = every parsed analysis of included studies; a check flips the label.
- Match = the lab's matcher (accepted or uncertain). Dementia's expert file pools several papers per entry,
  so there a pipeline analysis counts as matched if >= 50% of its foci lie within 2 mm of the pooled entry.
- Influence (no truth used) = 1 - r2(current map, map with this decision reversed), exact.
- P(error) = L2 logistic regression trained on the other eight projects only.
- Truth scenarios: LENIENT (not in the expert list = should be out), main because it is the brief's
  definition; STRICT (only decisions the experts demonstrably made: papers in their list, or in their
  adjudicated pool for social and dementia; a check on anything else changes nothing).

## Primary metric
share_20 = (r2 after 20 checks - r2 before) / (r2 after checking all - r2 before), against the expert map,
raw z in brain. Mean over targets whose achievable gain is >= 0.02; interval by bootstrap over projects.
Because a ratio is fragile, the pooled ratio (mean gain at 20 / mean achievable gain) is reported beside it
and both must tell the same story.

## Numbers that decide it
- WIN: influence x P(error) has share_20 >= 50% AND beats low-confidence by more than 5 points with a 95%
  interval above 0 AND beats "most foci first" with an interval above 0.
- KILL: it beats low-confidence by 5 points or less.
- In between (beats low-confidence, but < 50%, or no better than most-foci): the ranking helps, but the
  audacious claim ("20 checks buy most of it") or its mechanism ("influence, not size") is false. Say so.

## Nulls and baselines
Random over all; random among studies now contributing to the map; most foci first; P(error) alone;
influence alone; oracle (greedy on true gain; upper bound).

## Stopping rule
For a stated error rate q among unchecked items, simulate flips and report the 5th percentile X of
r2(map now, map after flips). Validate: is r2(map now, fully audited map) >= X at the true remaining error
rate, and at the upper 95% bound estimated from random checks? Target coverage 95%. KILL the simple version
if coverage < 85%; then report the correction it needs (fitted leave-one-project-out).

## My guess
Achievable gain ~ +0.15 r2. share_20: random ~10%, low-confidence ~10%, most foci ~25%, influence x P ~30%,
oracle ~60%. So I expect "beats confidence, but nowhere near most of it", and that most-foci-first gets
most of the way to influence. I expect the simple stopping rule to under-cover, because errors are
systematic (one misread criterion) rather than independent.
