# Bet B: hidden overlap

**Verdict: inconclusive, by the rule written down beforehand** (`PREDICTION.md`).

Meta-analyses of brain coordinates treat every experiment as a separate group of people. This bet asked how often different papers in the same
expert-curated meta-analysis share participants, and whether it changes the result. Nine published reviews, 35 meta-analyses, 1,062 studies.

- **It happens.** 46 of 1,062 studies (4.3%, 95% interval 2.4 to 6.7%) share participants with another study in the same review, confirmed.
  Adding probable cases gives 97 (9.1%, 5.4 to 14.1%). The confirmed count is probably a floor; the probable count is not, since some may be
  wrong. Only 12 of the 22 confirmed pairs rest on an explicit statement, and those alone give 24 studies (2.3%).
- **The overlap we could find does not matter much.** Merging it moves the maps more than merging random papers does, but only slightly
  (median r² 0.997), and simulated false positives stay where they were (4.8% against 4.6%).
- **The overlap we could not check probably matters little too.** Even if every undecidable pair shared participants, at the similarity those pairs
  actually show (0.029) false positives would be 3.9%. Giving them the similarity of confirmed pairs (0.126) would push it to 9.3%, a stress test.
- **The larger problem is inside papers.** Counting several contrasts from one paper as separate experiments raises simulated false positives to
  14.6% (median of 14 meta-analyses, range 3 to 70%; about 13% across all 35). Merging them by paper brings the rate back to 3.8%.
- **It does not threaten the pipeline's score.** Merging by paper moves the mean agreement with experts from r² 0.564 to 0.559.

![Summary](figures/overlap_summary.png)

## How far to trust the reading

**Detection sensitivity is low, so the confirmed count is probably a floor.** We hid 34 pairs that the dementia review's authors had themselves merged as
overlapping. Readers confirmed **1 of 34**, called 3 confirmed or probable and 12 overlapping at any strength, and could not decide **22 of 34**. They
never called one "different". Missing text is one cause, since only 5 of the 34 pairs had open full text for both papers. It is not the only one: of those 5, none was confirmed and 3 stayed undecided.

| Check | Result |
|---|---|
| Hidden pairs the experts had merged (34) | 1 confirmed, 3 confirmed or probable, 12 any, 22 cannot tell, 0 "different" |
| Hidden pairs with no shared author (20) | 0 called overlapping |
| Pairs sharing one minor author (120 read of 628) | 0 called overlapping |
| Blind second reading (160 pairs) | 87% agreement, kappa 0.77; kappa 0.95 for confirmed or probable |
| Quotes checked by code against the source text | 0 failures |

So the readers rarely see overlap that is not there, agree with each other, and miss much of what is.

## What was found

Of 860 pairs of papers with a real author link, 483 could be decided.

| Full text available for | Pairs | Decidable | Confirmed | Confirmed or probable |
|---|---|---|---|---|
| neither paper | 568 | 255 | 6 | 16 |
| one paper | 198 | 140 | 8 | 15 |
| both papers | 94 | 88 | 8 (8.5%) | 22 (23%) |
| all | 860 | 483 | 22 | 53 |

- With both texts open, 23% of linked pairs overlap, against 3% with neither. Applying the both-open rates to all 860 pairs would give about 60
  confirmed pairs (26 to 104) rather than 22. This assumes open-access pairs resemble the rest, which was not tested; they are more recent.
- Of the 22 confirmed pairs, 12 rest on an explicit statement, 7 on matching sample details and 3 on copied coordinate lists. One more pair, found only
  through its coordinates, is counted in the study totals.
- Overlap was mentioned by one of the two papers in 11 of the 22, not mentioned in 5, and unknown in 6 for lack of text. For probable pairs: 2, 17 and 12.
- Shared public datasets play almost no part. This is laboratories reusing their own samples across papers, which is normal practice. It is a
  property of the literature, not misconduct, and nothing here should be read as a claim about any paper. Pairs are not listed in this folder.

### Did the original authors already handle it?

Between papers, partly. The executive-function and PTSD reviews say they excluded overlapping samples; the dementia review merged 35 papers into shared
entries. We still found confirmed overlap in the first two and probable overlap in the third, which shows how hard it is to spot, not carelessness. Within papers, no: the reviews' own input files list
each contrast as its own experiment, and two reviews say so openly. Our lab scripts do the same, so they copy the published practice faithfully. So does NiMARE by default; Neurosynth Compose already merges by paper. We could
not read the methods of the substance-use and emotion-regulation reviews.

## Does it matter?

| | Papers sharing participants (confirmed) | ... or probable | Contrasts within a paper |
|---|---|---|---|
| Meta-analyses with something to merge | 23 | 29 | 33 |
| r² with the unmerged map, median (lowest) | 0.997 (0.985) | 0.995 (0.981) | 0.971 (0.845) |
| Overlap of significant areas (Dice), median | 0.99 | 0.98 | 0.91 |
| Significant voxels, median change | -2% | -4% | -15% |
| ... after the same number of random merges | -0.2% | -0.8% | -3% |
| Clusters lost | 4 of 300 | 7 of 343 | 21 of 394 |
| Below the 5th percentile of random merges | 15 of 23 | 18 of 29 | 25 of 33 |

Papers in overlapping pairs report more foci than average (1.4 times the brain coverage), which could have produced this result by itself. Against random papers of matched
size the real merges still stand out in 18 of 23. Against same-lab papers judged to have different people they do in 9 of 16. The 35 meta-analyses are not
independent of one another; counted by review, 6 of 8 show the effect.

### False positives when nothing converges

Random foci, real numbers of experiments and foci, and only the overlap differs. Share of maps with any significant voxel, 14 meta-analyses:

| Scenario | Median | Range | All maps |
|---|---|---|---|
| One experiment per paper, nobody shared | 3.9% | 2.3 to 8.5% | 4.6% |
| Papers share people, foci as similar as measured | 3.8% | 1.8 to 8.6% | 4.8% |
| Papers share people, foci fully repeated | 7.0% | 2.7 to 14.5% | 7.6% |
| Every undecidable pair shares people, foci as similar as those pairs really are (checker's run) | 3.9% | 2.3 to 10.3% | 5.2% |
| Stress test: the same, foci as similar as in confirmed pairs | 9.3% | 3.4 to 24.6% | 9.6% |
| One experiment per contrast, all independent | 4.2% | 1.2 to 12.8% | 4.5% |
| Contrasts of a paper half as similar as measured | 7.9% | 2.0 to 35.8% | 9.6% |
| Contrasts of a paper as similar as measured | 14.6% | 3.2 to 69.6% | 21.2% |
| The same, merged by paper before fitting | 3.8% | 1.4 to 9.2% | 3.9% |

The difference between the first two rows is 0.2 points (-0.1 to +0.5). In the stress test 38% of studies would share participants, 28 of 398 clusters would
be lost, and 8 of the 14 meta-analyses would pass 7.5%.

## Against the written thresholds

| Rule | Needed | Found | Met? |
|---|---|---|---|
| Confirmed share of studies | at least 5% to win, below 3% to kill | 4.3% (2.4 to 6.7%) | neither |
| (a) Real merges move maps more than random ones | in more meta-analyses than chance | 15 of 23; 9 of 19 without the five pairs found through their coordinates, which is the fairer count | yes |
| (b) False positives from shared papers alone | at least 7.5% | 4.8% | no |

3 to 5% was declared inconclusive in advance, and so were bounds on opposite sides of the line (4.3% and 9.1%). The forecast was 8% confirmed (range 4 to 15%) and maps that could not be told from
random merging. The first was high but in range; the second was wrong, since there is a small, detectable effect. The within-paper result was predicted, and by the same rule does not rescue the bet.

## The strongest arguments against this

1. **The floor could be far below the truth.** At 1 of 34 sensitivity, 4.3% says little about the real rate, and pairs we could not
   decide were not shown to be separate people. Their coordinates are barely more alike than those of unrelated papers (0.029 against 0.016), which is why we think they matter little.
2. **The within-paper effect may be about tasks, not people.** Contrasts from the same people are alike (0.17 on a scale from 0, chance, to 1), but so are contrasts from *different* people in
   one paper (0.14, interval 0.09 to 0.18, only 15 papers). Some of that likeness is real activation specific to that paper's task. The simulation counts it as false convergence, which is right for the claim
   "many papers agree" and too harsh for "this region responds". So the error is real, but it has not been shown to come from shared participants.
3. **The similarity of overlapping papers rests on 15 pairs** (0.13, interval 0.06 to 0.20). Five pairs found through their coordinates were left out because using them would be circular; they are far more alike (0.42).

4. **One comparison row is not clean.** With all contrasts independent, the largest target (social, all) still shows 12.8% false positives, and merging leaves 9.2%. This is an effect of the
   brain's edge: it falls to 1.4% when simulated foci may land up to 10 mm outside the mask.

## Does merging by paper change the pipeline's score against experts?

Unplanned, added 2026-12-26. All 27 scored targets were refitted with one experiment per paper on both sides (`scripts/19_effect_on_benchmark.py`,
`tables/benchmark_merged.csv`).

| Mean over 27 targets | Every contrast separate (as published) | Merged by paper | Change (95% interval, resampling reviews) |
|---|---|---|---|
| r², pipeline against expert | 0.564 | 0.559 | -0.005 (-0.020 to +0.008) |
| r², search-only baseline against expert | 0.440 | 0.444 | +0.004 (-0.011 to +0.017) |
| Dice, pipeline against expert (26 targets) | 0.515 | 0.504 | -0.011 (-0.031 to +0.011) |
| Targets where the pipeline beats the baseline | 26 of 27 | 25 of 27 | |

The comparison with experts holds. The maps themselves get smaller: the median expert map keeps 84% of its significant voxels and the median pipeline map 76%,
since the pipeline enters more contrasts per paper (median 3.1 against 1.6). Two pipeline maps, PTSD (7 papers) and nicotine (12 papers), lose every significant voxel.

## The number of independent samples

Contrasts entered, separate groups when a paper reports distinct ones, papers, then groups of people after merging shared samples at three strengths of
evidence. The last three columns are r² with the unmerged map; for shared papers the unmerged map has one experiment per paper.

| Review / meta-analysis | Contrasts | Distinct groups | Papers | Confirmed | + probable | + weak | r² by paper | r² confirmed | r² + probable |
|---|---|---|---|---|---|---|---|---|---|
| cue_reactivity / 1_reward_neutral_2020_wbonly | 221 | 172 | 161 | 157 | 149 | 144 | 0.982 | 0.998 | 0.994 |
| cue_reactivity / 2_drug_neutral_2020_wbonly | 137 | 114 | 113 | 110 | 103 | 99 | 0.985 | 0.999 | 0.986 |
| cue_reactivity / 3_natural_neutral_2020_wbonly | 84 | 59 | 50 | 49 | 48 | 47 | 0.963 | 0.996 | 0.996 |
| decision_making / adm_july2019 | 58 | 41 | 41 | 40 | 38 | 38 | 0.944 | 1.000 | 0.998 |
| decision_making / rdm_july2019 | 103 | 74 | 65 | 62 | 60 | 59 | 0.970 | 0.995 | 0.993 |
| decision_making / perceptual_dm_july2019 | 65 | 35 | 34 | 33 | 33 | 33 | 0.971 | 0.992 | 0.992 |
| dementia / all | 31 | 31 | 29 | 29 | 27 | 27 | 0.993 | - | 0.992 |
| dementia / decrease | 26 | 26 | 24 | 24 | 22 | 22 | 0.991 | - | 0.989 |
| dementia / functional | 18 | 18 | 17 | 17 | 16 | 16 | 0.983 | - | 0.991 |
| dementia / structural | 19 | 19 | 18 | 18 | 17 | 17 | 0.997 | - | 0.991 |
| emotion_regulation_2022 / decrease | 128 | 89 | 86 | 85 | 81 | 78 | 0.983 | 0.998 | 0.997 |
| emotion_regulation_2022 / increase | 24 | 18 | 18 | 17 | 17 | 16 | 0.967 | 0.985 | 0.985 |
| emotion_regulation_2022 / maintain | 94 | 59 | 59 | 58 | 56 | 53 | 0.947 | 0.999 | 0.996 |
| emotion_regulation_2022 / reappraisal | 154 | 91 | 88 | 86 | 82 | 79 | 0.977 | 0.996 | 0.995 |
| executive_function / all | 259 | 181 | 179 | 176 | 176 | 170 | 0.989 | 0.997 | 0.997 |
| executive_function / working_memory | 124 | 73 | 71 | 69 | 69 | 68 | 0.973 | 0.993 | 0.993 |
| executive_function / inhibition | 96 | 76 | 75 | 74 | 74 | 72 | 0.989 | 0.995 | 0.995 |
| executive_function / flexibility | 23 | 21 | 21 | 21 | 21 | 19 | 1.000 | - | - |
| problem_solving / global_calculationandvisuospatialandword_mni_final | 281 | 134 | 131 | 126 | 125 | 125 | 0.966 | 0.999 | 0.998 |
| problem_solving / calculation_mni_final | 100 | 41 | 41 | 39 | 39 | 39 | 0.941 | 0.996 | 0.996 |
| problem_solving / wordproblems_mni_final | 93 | 45 | 43 | 41 | 40 | 40 | 0.920 | 0.997 | 0.994 |
| problem_solving / visuospatialreasoning_mni_final | 88 | 51 | 50 | 49 | 49 | 49 | 0.952 | 0.995 | 0.995 |
| problem_solving / demand_mni_final | 41 | 24 | 22 | 22 | 22 | 22 | 0.935 | - | - |
| social / affiliation_merged | 106 | 34 | 34 | 34 | 34 | 34 | 0.869 | - | - |
| social / self_merged | 206 | 70 | 65 | 63 | 63 | 63 | 0.845 | 0.986 | 0.986 |
| social / others_merged | 407 | 131 | 123 | 122 | 121 | 120 | 0.950 | 0.997 | 0.996 |
| social / soccomm_merged | 381 | 102 | 101 | 101 | 101 | 100 | 0.917 | - | - |
| social / all_merged | 856 | 249 | 238 | 236 | 234 | 232 | 0.959 | 0.999 | 0.999 |
| vbm_of_ptsd / nonptsdgtptsd_merged | 25 | 23 | 22 | 21 | 20 | 20 | 0.927 | 1.000 | 0.985 |
| vbm_of_substance_use / all_drug_classes | 87 | 86 | 82 | 81 | 78 | 76 | 0.996 | 0.999 | 0.995 |
| vbm_of_substance_use / alcohol | 22 | 22 | 21 | 20 | 19 | 19 | 0.999 | 0.996 | 0.981 |
| vbm_of_substance_use / nicotine | 17 | 17 | 16 | 16 | 15 | 14 | 0.980 | - | 0.997 |
| vbm_of_substance_use / opioids | 12 | 12 | 12 | 12 | 11 | 11 | - | - | 1.000 |
| vbm_of_substance_use / stimulants | 18 | 17 | 17 | 17 | 17 | 17 | 1.000 | - | - |
| vbm_of_substance_use / cannabis | 12 | 12 | 12 | 12 | 12 | 12 | - | - | - |

## A screening tool

`scripts/overlap_check.py` flags pairs worth a look from PubMed records alone, with no language model. It needs only numpy.

```
python scripts/overlap_check.py --pmids list.txt
python scripts/overlap_check.py --studyset nimads_studyset.json --fulltext --csv flags.csv
```

| Level | Against our 53 confirmed or probable pairs | Against the dementia authors' 324 merged pairs |
|---|---|---|
| medium (default) | finds 77% (91% of confirmed); 18% of flags are right, 36% of the decidable ones | finds 36%; 95% of flags are right |
| high | finds 23%; 55% right, 75% of decidable | finds 3%; all 11 flags are right |
| high, with `--fulltext` | finds 42% (68% of confirmed); 65% right, 79% of decidable | same as high |

The first column is optimistic: there was no separate test set, and nearly all pairs that were read had a shared author. The second is the fairer test, though one research group supplies most of it.
A flag is a reason to read two methods sections, not a finding.

## Independent check

A second agent rebuilt the simulation from the raw coordinates with its own code before reading this page, then tried to break each claim.

| Meta-analysis | Checker, contrasts separate | Checker, merged by paper | This page, separate |
|---|---|---|---|
| PTSD | 8.0% (6.5 to 9.8) | 1.2% | 3.4% |
| Perceptual decisions | 18.1% (15.8 to 20.6) | 3.0% | 14.0% |
| Reappraisal | 22.4% (19.9 to 25.1) | 3.3% | 14.6% |
| Executive function, all | 23.0% (19.8 to 26.5) | 4.5% | 12.8% |
| Working memory | 36.0% (33.1 to 39.0) | 3.7% | 23.4% |
| Social, affiliation | 47.7% (44.6 to 50.8) | 2.9% | 49.4% |
| Calculation | 91.8% (89.9 to 93.3), overshoots | 2.4% | 30.2% |
| Social, all | 65.7% (60.1 to 70.8) | 9.7% | 69.6% |

- **Stands:** the within-paper result. With each review's own similarity the median is 16.2%. The checker also confirmed by running NiMARE 0.21 and 0.22 that each analysis counts as an experiment.
- **Stands:** the benchmark result. Ten of the 27 targets were refitted with NiMARE's own `combine_analyses()` and match to four decimals.
- **Changed after the check:** the ceiling became a stress test, "both are floors" became "the confirmed count is probably a floor", and the figure's title no longer says that shared participants cause the
  within-paper effect.
- **Known mismatch:** script 19 counts an entry that holds two papers as one paper; script 08 splits it (176 against 179 papers for executive function).
- **Not checked:** error rates for ALE, cluster-level or Monte Carlo correction, the evidence behind individual pairs, the screening tool's scores, and the benchmark errors below.

The checker's code is in `scripts/independent_check/`.

## Errors found in the benchmark

`tables/gold_record_notes.csv` lists 17 records to fix, each checked against the raw file: nine entries that hold two papers under one id, three wrong PMIDs, one pair of swapped contrasts, and four doubtful
sample sizes. The double entries and wrong PMIDs come from the step that matched author and year to PubMed, not from the experts' files. Eight entries still have no PubMed record and could not be judged.

## Not done, or not verified

- No paywalled text was read. 568 of 860 pairs were judged from abstracts, coordinates and sample sizes alone.
- 508 of the 628 pairs linked by one minor author were not read. None of the 120 read overlapped, so at most about 16 of the 628 should.
- No author was asked. "Confirmed" means confirmed from the text.
- The simulation covers 14 of 35 meta-analyses, one method (MKDA density, 10 mm, FDR 5%), on every second voxel. ALE and cluster-level correction were not tried.
- Pooling a paper's foci into one experiment is one way to merge; averaging or picking one contrast could differ.
- Overlap between the nine reviews was not studied.

## Files

- `scripts/` run in numbered order; `common/fastmkda.py` does the fitting. `scripts/reader_prompt.md` is the prompt every reader got. Steps 10 to 18 need the private files below.
- `tables/` holds totals per review, meta-analysis and scenario, plus the list of studies in the benchmark.
- `work/` is not in the repository. It holds article text, the readers' answers with quotes, and `work/pairs/`: every file that names the two papers of a pair.
- `PREDICTION.md` was written first; its last section lists every deviation, including one simulation run that was discarded for a calibration error.
