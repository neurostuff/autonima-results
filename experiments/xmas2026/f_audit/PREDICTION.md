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

---
## Deviations

**2026-12-25, after seeing the primary study-level result for 25 of 31 targets and the error anatomy (script 07).**
Nothing above was changed. What I had seen: influence x P(error) ~18% at k=20, low-confidence ~3%, most-foci ~16%,
oracle ~86%; and that removing false inclusions is worth about nothing (project-mean -0.001 r2) while adding
what the pipeline missed is worth +0.132. Because the follow-up below was thought of after seeing that, it is
EXPLORATORY: its probabilities are still fitted on other projects only, but its idea came from these data.

Follow-up strategies (written before running them):
- `omit_x_p`: P(the right answer would ADD something) x influence of adding one of the study's unselected
  analyses (median addition when no coordinates are on file).
- `signed`: c_add * P(add) * infl_add + c_rm * P(remove) * infl_rm, the two constants fitted on the other
  projects by least squares on the true gain of each single correction.
Bar: beats "most foci first" at k=20 by more than 5 points, interval above 0, on `initial`; same sign on `untuned`.

Controls (written before running them):
- C1 removals: compare removing the wrong inclusions with removing the same number of random contributing rows.
- C2 additions: compare adding the missed expert analyses with adding the same number of random unselected
  analyses from included papers.

Engineering deviation: the first audit run divided experiments out of the null one after another and lost
accuracy after many removals (found because one full audit disagreed with a fresh fit, 0.729 v 0.771). The null
is now rebuilt from scratch after every applied change; all curves were discarded and rerun.
Unplanned addition: the `window` scenario (expert "no" believed only inside the expert papers' year range).

**2026-12-26, before running it.** Leak test for the exploratory "omissions matter" result: analyses that are added
are themselves part of the expert map, so agreement could rise by construction. Split the expert papers at random into
halves A and B; reference = map of A only. Compare adding the missed analyses from A (circular), from B (not in the
reference) and the same number of random unselected analyses. If B gives no gain over random, the omission result is
circular and must be withdrawn. Ten splits per target, `initial` tier.
Also added: `foci_in_map` (only studies in the map, by selected foci), the exact simple rule someone would ship.

**2026-12-26, after the leak test, before running the next one.** Result: missed analyses in the reference add +0.096 r2,
missed analyses not in the reference +0.009 (`initial`) and -0.001 (`untuned`). The omission finding is therefore
mostly circular and is withdrawn as a claim about map quality. The same flaw could carry the primary metric itself,
so: DISJOINT TEST. Reference = expert map of a random half A of the expert papers. Every paper in A is removed from
the pipeline's map, before and after the audit, so no paper is on both sides. Compare r2 before, after a full audit,
after 20 checks by influence x P(error) and by most foci. For scale: the experts' own other half (map of B v map of A).
Ten splits per target, both tiers. If a full audit gains nothing here, "auditing improves the map" is not supported
beyond "auditing makes the paper list match the experts' list", and that must lead the report.

**2026-12-26, after the disjoint test, before running its controls.** Result: with no shared papers a full audit LOWERS r2
(`initial` -0.080 [-0.135, -0.023], `untuned` -0.106), and so do 20 checks. The boring explanation to rule out: larger maps
of any task activity predict any other map (a generic pattern), so removing studies looks bad whatever they are.
Controls: (i) `off_target`: as many of the run's unselected analyses as are in the map; (ii) the same comparisons on
PARTIAL r2, after regressing a generic map (all analyses selected in the other eight reviews) out of both maps;
(iii) `add_only`, and `full_strict` (only decisions the experts demonstrably made). If the loss disappears or reverses in
(ii), the claim becomes "auditing does not help / helps only the topic-specific part", not "auditing hurts".

**2026-12-26, after the controls.** They did not rescue the audit: with the generic map removed a full audit still lowers r2
(`initial` -0.068 [-0.115, -0.018], `untuned` -0.081), and with strict truth it does nothing (+0.007, -0.008). So the wording
is "auditing was not shown to help; under the main definition of wrong it lowers agreement". Added last, after seeing all of
the above: 20 checks under strict truth by both rules (no effect: `initial` -0.002 and -0.001; `untuned` -0.007 and -0.003).
