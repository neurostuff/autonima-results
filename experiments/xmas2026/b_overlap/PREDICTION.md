# Prediction, written before any overlap was looked at

Written 2026-12-25, after reading how the nine gold studysets are structured (counts of studies, analyses
and targets) and before fetching any paper record, forming any candidate pair or fitting any map.

## Question
Coordinate-based meta-analysis (CBMA) treats each experiment as an independent sample. In published,
expert-curated meta-analyses, how often is that false, and does it change the maps or the error rate?

Two layers, kept separate throughout:
1. **Within-paper**: several contrasts from the same participants in one paper, each entered as its own experiment.
2. **Cross-paper**: different papers whose participants are partly or wholly the same people. This is the "hidden" layer.

Known before starting: three of the nine reviews say they excluded or merged overlapping samples (executive
function, PTSD, dementia; dementia's gold file already bundles papers from one cohort into one entry). Whether
the source reviews merged contrasts by subject group is checked in the Sleuth files before anything is called a flaw.

## Definitions
- Universe: the studies in each project's merged gold studyset that feed at least one of the 35 targets.
  Dementia's already-merged entries count as one study each (overlap that *remains* after the experts' merging).
- **Confirmed** overlap: a verbatim statement in either paper that participants are shared, or matching sample
  numbers (n, sex split, age mean/SD) with shared authors that leave no reasonable alternative, or a copied
  coordinate list from the same participants.
- **Probable**: same group, same recruitment, strongly matching but not identical sample details, no statement.
- Cannot tell / different count as no overlap for the lower bound; "cannot tell" is reported separately.

## Primary metric
Share of studies, pooled over the nine reviews, that share participants with at least one other study in the
same review (confirmed only). 95% interval from a bootstrap over reviews and studies.

- **Success** (the problem is real and it matters): confirmed share >= 5%, AND at least one of
  (a) merging same-sample papers changes the maps more than merging random papers: r2 with the unmerged map below
  the 5th percentile of the random-merge null in more targets than chance allows (binomial p < .05 over targets
  that have a merge), or
  (b) in simulation with the observed overlap structure and an *empirically calibrated* within-sample similarity,
  the nominal 5% family-wise false-positive rate of the FDR-corrected map rises to >= 7.5% from cross-paper
  overlap alone.
- **Kill**: confirmed share < 3%, OR (neither a nor b holds).
- Between 3% and 5%, or the two bounds (confirmed vs confirmed+probable) falling on different sides: inconclusive.

The same tests are run for layer 1, reported separately. A large layer-1 effect does not rescue the bet on layer 2.

## Null / baseline
- Random-merge null: same number and sizes of merges, among randomly chosen papers of the same target (1,000 draws).
- Simulation null: identical foci counts, zero within-sample correlation.
- Leak control for the calibration: papers from the *same lab but different participants*. If their coordinates
  agree as much as same-participant papers do, the similarity is about paradigm and lab, not about participants.

## Detector
`scripts/overlap_check.py`, no LLM. Scored against the adjudicated pairs, and, as an external check nobody here
labelled, against the groupings the dementia review's own authors made.

## My forecast, for calibration
Confirmed 8% (range 4-15%), confirmed+probable 15%. Maps barely move under layer 2 (r2 > .97) and are not
distinguishable from random merging. Layer 1 moves them far more and inflates false positives substantially;
layer 2 inflates little. So I expect the literal bet to be killed on "does it matter" and layer 1 to be the finding.

## Deviations (added 2026-12-25, after the results were in; nothing above this line was changed)
- Adjudication was done by separate reader agents, in batches, all with one fixed prompt. I read the confirmed pairs and the close calls
  myself and moved four: two from confirmed to probable, one from probable to confirmed, and one added on the strength of its copied coordinates.
- Pairs whose only link is one minor shared author (628) were sampled (120 read), not all read.
- 1,000 random merges were used for the confirmed bound; 250 for the two looser bounds; 200 for the within-paper merges.
- Added after planning: a null that merges same-lab papers judged to have different people, and a null that merges papers of matched size
  (overlapping papers report more foci than average, so a plain random merge was too easy a comparison).
- Similarity for the simulation excludes the five confirmed pairs that were found through their coordinates; including them would be circular.
- A first simulation run was thrown away: its calibration compared papers against others of a different size, which set the copied share too low
  (to zero in one target). The rerun uses size-matched baselines. The discarded outputs are in `work/sim_uncalibrated_baseline/`.
- The simulation covers 14 of the 35 targets (at least one per review), on every second voxel in each direction, with 1,000 maps per
  paper-level scenario and 500 per contrast-level scenario.
- 2026-12-26: added a ceiling analysis (`scripts/14b_ceiling.py`) after the main results were known. It treats every undecidable pair as sharing
  participants, because the overlap count is a floor and "no effect at the floor" does not mean "no effect".
- 2026-12-26: files that name the papers in a pair were moved out of the public folder; all numbers were recomputed afterwards and did not change.
