# How reproducible is an expert meta-analysis, and is the benchmark the limit?

The pipeline matches expert maps at a mean r² of 0.56 over 27 targets. Whether that is good depends on what a second expert team
would score, and nobody had measured it. This experiment estimates it from the expert papers themselves.

**Verdict: inconclusive, by the rule written in advance.** A second expert review with the same paper overlap would score a mean r² of
about 0.65, not 1. The pipeline reaches **87% of that** (95% interval 76 to 96% by the method planned in advance, 79 to 95% without counting the noise between papers
twice, and 88 to 89% as the estimate once a small bias is corrected). This forgives papers the pipeline missed. At the overlap typical of human
reviews the score is 83%. "The benchmark is the limit" needed at least 90%, so it is
not supported. "There is large room" needed less than 80%, so that is not supported either.

![Left: observed r² against the ceiling for 27 targets. Right: the ceiling rises from 0.41 with no shared papers to 1 with all shared.](figures/fig1_ceiling.png)

| Rule in `PREDICTION.md` | Needed | Found | Met? |
|---|---|---|---|
| Win: "the benchmark is the limit" | score ≥ 0.90 and lower bound ≥ 0.80 | 0.866, lower bound 0.76 to 0.80 depending on method | No: 0.866 is below 0.90 |
| Kill: ceilings are already high | ceiling > 0.9 in ≥ 14 of 27 targets | 0 of 27 | No |
| Kill: clear room to improve | score < 0.80 with upper bound < 0.90 | 0.866, upper bound 0.957 | No |

The score is observed r² divided by ceiling r², both averaged over targets. For scale, expert maps of *other* topics score 0.20
(0.14 to 0.25) and the lab's search-only baselines score 0.71 (0.51 to 0.83). The pipeline beats the baselines on 26 of 27 targets.

## Read this before quoting 87%

![Left: the score ranges from 0.69 to 1.23 across ceilings. Right: 61% off-topic additions would give the same score.](figures/fig2_limits.png)

**1. The number depends on which ceiling is used.**

| Ceiling | What it assumes | Ceiling r² | Score |
|---|---|---|---|
| No credit for shared papers | Shared papers are treated as if they were different papers. Too low, since both teams read the same tables | 0.46 | **1.23** (1.04 to 1.67) |
| **Main** | The second team codes shared papers exactly as the first did, and adds new papers of equal relevance | 0.65 | **0.87** (0.76 to 0.96) |
| Main, given the actual shared papers | The same, but not treating the shared papers as a random sample | 0.67 | 0.85 (0.72 to 0.94) |
| Bootstrap | Added papers are redrawn from the expert's own list. Circular, so too high | 0.79 | **0.71** (0.63 to 0.78) |
| 75% overlap | A second team with as many papers as the first, sharing 75% of them; the pipeline shares 48% | 0.81 | 0.69 (0.60 to 0.76) |

The main ceiling was chosen before any result, and it is an upper bound on its own terms, because no real team would code shared papers
identically. It is not an upper bound on what a more thorough team could reach. The last row shows why: the main score forgives the
pipeline for every expert paper it missed.

**2. In individual targets, the pipeline often falls below simulated replicates that code shared papers identically.** That is so in 13 of 27 targets
(below the 5th percentile, where chance predicts 1 or 2). It drops to 9 after the bias correction, to about 6 if the replicates code shared papers the
way real people seem to, and to 5 once the ceiling's own uncertainty is added. The pipeline is above the replicate median in 2. So a shortfall
remains, but how systematic it is depends on those choices.

**3. The score is a weak test of relevance.** I replaced part of a second review's added papers with papers from other topics. It took 61%
off-topic additions (30 to 85% across the score's interval) to bring the score down to the pipeline's. This does not mean that 61% of
the pipeline's additions are irrelevant. It means that this score could not tell us if they were. At real review sizes the figure is about 65%, or 52% if
the off-topic papers all share one topic.

**4. The score assumes a second team would share the first team's taste in papers.** If the two teams' literatures correlated at 0.956 rather than 1,
the score would be 0.90, and at 0.84 it would be 1. The older and newer halves of the expert lists already correlate at 0.956. The one direct test is
weaker still: the 27 papers found only in the 2020 emotion-regulation review ("decrease") correlate at 0.44 with the benchmark map, against 0.70 for
random benchmark subsets of the same size. So 87% may be too low, by an amount nobody has measured.

## What the ceiling does establish

- **Most of the distance to a perfect score is the ceiling, at realistic overlaps.** At the pipeline's own overlap, 80% (71 to 91%) of the gap between
  0.56 and 1 is the ceiling, which counts missed papers as ceiling. At human-review overlap it is 74%, and at 75% overlap 42%. In the first case, about 9%
  (4 to 14%) comes from coding shared papers differently and 11% (0 to 22%) from the papers it added.
- **Which targets look hard is mostly a property of the expert set.** The agreement expected between two independent expert reviews, computed
  without any pipeline data, correlates with the pipeline's r² at 0.84 (0.67 to 0.95) across targets.
- **Two independent expert reviews of the benchmark's size, sharing no papers, would agree at a mean r² of only 0.41** (0.28 to 0.50).
- **Tuning raised r² mainly through overlap.** From the first configurations to the best, r² rose 0.05 and the ceiling rose 0.04. The score rose
  0.03 (0.00 to 0.06). The untuned runs score 0.86, so tuning on the benchmark does not explain the result.
- **Exploratory: against expert papers the pipeline never used, its map does about as well as the expert's own.** Estimated closeness to the limit of the
  expert literature is 0.74 for the pipeline and 0.76 for the expert map (ratio 0.97, 0.92 to 1.01). The pipeline usually has more papers, which helps
  it, and this measure is no better than the score at spotting irrelevant ones.
- **The room is concentrated.** The three cue-reactivity targets hold about a quarter of the net shortfall. Natural reward (0.62) and all rewards (0.75)
  are the clearest cases. PTSD scores 1.88, but its 7 papers are too few to score: 27% of random 7-paper
  subsets of the expert's list do as well. Without it the score is 0.85.

## Does the estimator work?

The model has one free number per target, the ratio of shared signal to single-paper noise, taken from random split halves of the expert's
papers. Papers are always the unit, never contrasts.

| Check | Result |
|---|---|
| Refit the 27 published r² values | Largest difference 0.0000 |
| Predict agreement at sizes the model did not see (128 cells) | Mean absolute error 0.015, bias +0.008 (allowed: 0.03) |
| Second expert team simulated from held-back expert papers, which should score 1 | 0.98 (allowed: 0.95 to 1.05) |
| Correct the main score for that 2% bias | 0.89 (0.78 to 0.98), still short of 0.90 |
| Leave out one project at a time | 0.85 to 0.89 |
| Use the pipeline's own noise per paper | 0.87 (0.76 to 0.96) |

The largest size I could check directly is 80 papers per review. Ceilings for the biggest targets extrapolate from their halves.

### Real second human teams

The benchmark's source data hold three other published meta-analyses of nearly the same questions, giving five comparisons.

| Second human team against the benchmark | Papers shared | r² | Its own ceiling | Score | Pipeline's score, same target |
|---|---|---|---|---|---|
| n-back 2005 vs working memory 2012 (different authors) | 19 of 24 | 0.74 | 0.74 | 1.00 | 0.92 |
| Smoking 2016 vs 2022 (overlapping authors) | 13 of 14 | 0.28 | 0.77 | 0.37 | 0.54 |
| Emotion regulation 2020 vs 2022, decrease (same lead) | 73 of 100 | 0.86 | 0.94 | 0.92 | 0.86 |
| Same, increase | 17 of 23 | 0.91 | 0.86 | 1.06 | 0.85 |
| Same, maintain | 54 of 65 | 0.90 | 0.92 | 0.98 | 0.81 |

Only the first pair is a truly separate team, and humans beat the pipeline in four of five. The emotion-regulation humans coded shared papers
almost identically (r² 0.90 to 0.99, against 0.58 to 0.81 for the pipeline), which is what one group reusing its own data would do. The smoking pair shows
that two published reviews of 14 and 16 papers can share 13 and still disagree.

**Is 48% overlap unusually low?** I compared the paper lists of open-access reviews on four questions (18 pairs). Overlap, as the geometric mean of
the two shares, averages 0.54 (range 0.14 to 0.74), or 0.46 with equal weight per question. The pipeline averages 0.40 over all targets. On the
three benchmark questions I could check, it overlaps with the benchmark about as much as other human reviews do: alcohol 0.71 (humans 0.59 to 0.73),
reappraisal 0.53 (0.36 to 0.55), PTSD 0.48 (0.53).

## How many papers does a map need?

![Agreement of independent reviews by size, papers needed to stabilise, and prediction from split halves.](figures/fig3_saturation.png)

- **There is no usable rule of thumb in number of papers.** Two independent reviews agree at r² 0.5 once each has a median of 83 papers, but targets range from
  25 to 480. Only 67% fall within a factor of two of the median; I had required 80%.
- **A review's own split halves do work as a warning.** They predict agreement with an independent review with a mean absolute error of 0.04 (r = 0.92).
  Paper count alone gives 0.13 (r = 0.32). The "independent reviews" here are disjoint parts of one expert list, so real teams may agree less.
  (The right panel shows averages over 12 draws, which look tighter than single reviews.)
- **Maps stabilise late.** Reaching r² 0.9 with the final map takes about half to all of the papers: 85 of 176 for executive function, 163 of 238 for social, 16 of 16 for
  smoking. Publication order behaves like random order. This is largely a part-whole effect, not evidence that a literature has converged.

## Which expert findings survive reasonable choices?

![Emotion regulation, decrease: expert voxels coloured by how many of 7 runs find them.](figures/fig4_robustness_map.png)

Across 6 to 11 pipeline runs per target, 49% (40 to 57%) of the expert's significant voxels are significant in at least 90% of runs, 24% (19 to 30%)
in fewer than half, and 11% in none. Of all voxels found in at least 90% of runs, 36% are not in the expert map.

- Robust voxels are also the ones that replicate among experts: in random halves of the expert's papers they are significant 49% of the time, fragile
  ones 25%.
- **These runs are not independent.** They share a team, a search and a language model, and agree with each other (r² 0.79) far more than with the
  expert (0.56). Agreement across runs is not evidence of being right.
- One vote per search family gives 49% robust and 27% fragile. Excluding runs tuned on the benchmark leaves three or more runs in only four projects: 34% and 29%.
- Included: end-to-end runs that did their own search. Excluded: runs given the expert's paper list, runs on the authors' candidate pool, one archived
  run with the wrong date window, and search-only baselines. The list with reasons is `tables/multiverse_run_list.json`.
- Smoking has no significant expert voxels and is left out. The example map is the target nearest the median robust share among maps of at least 5,000 voxels.

## Independent check

A separate agent estimated the ceiling with its own code before seeing any result here (it had read the model's code). It got 0.89 (0.83 to 0.97) against our
0.87, and a mean ceiling of 0.63 against 0.65. Per target the two agree closely, except for flexibility (0.82 against 0.73). Native NiMARE reproduced four of
the maps exactly, and extrapolating to larger reviews adds a bias of only 1 to 2%. Two other ways to average give 0.93 (r instead of r²) and 0.90 (projects weighted equally).
Its corrections are included above. It did not test the multiverse section, the parsing of other reviews' tables, or the search-only baselines.

## What I predicted

| | Forecast | Found |
|---|---|---|
| Mean ceiling | 0.77 | 0.65 |
| Score | 0.74 (0.62 to 0.85) | 0.87 |
| Papers for two reviews to agree at r² 0.5 | 35 | 83 |
| Wrong-topic score | 0.25 | 0.20 |
| Expert voxels robust, fragile | half, a quarter | 49%, 24% |
| Noise-corrected correlation of the added papers alone with the expert literature | 0.8 to 0.9 | 0.97 (0.90 to 1.02) |

I expected experts to be more reproducible, and the pipeline to be further behind, than they are.

## Not done, or not verified

- No new human team re-ran any review. The ceiling is a model checked on subsets of one expert list, so it assumes that a second team has the same taste
  in papers. Real teams may differ more, which would lower the ceiling and raise the score (point 4 above).
- Intervals resample only eight projects, so they are rough. The planned interval adds paper-level noise to a project bootstrap that already contains
  it, so it is too wide. The bootstrap alone gives 0.80 to 0.94, and a t interval on the eight projects gives 0.79 to 0.95.
- I did not judge whether the papers the pipeline added are relevant. Point 3 above says the score cannot.
- Only r² has a ceiling here. Dice does not.
- The four dementia targets are not among the 27. The lab's repeat runs are not in the repository, so they are not in the multiverse.
- Included-study tables of the other reviews were parsed by code, with the cell text kept. I read them, but nobody checked them independently.

## Next step

Have a person judge about 200 of the papers the pipeline added, blind, mixed with expert papers and off-topic ones. That is what this score cannot see, and it
would separate "87% because reviews differ" from "87% because many of the additions are off-topic".

## Files

`tables/ceiling.csv` has one row per target and `tables/pooled.json` every pooled number. `tables/sensitivity.json`, `arms_pooled.json`, `second_teams.csv`,
`real_overlap.csv`, `saturation.csv` and `multiverse_summary.json` hold the rest. `PREDICTION.md` lists the rules, the forecasts and three dated deviations.

To rerun, call the scripts in `scripts/` in this order: 01, 02, 03, 04, 05, `06_ceiling.py 0 1`, 07, `08_arms.py initial untuned`, `08_arms.py baseline`,
09, 10, 11, 13a and 13 (download articles), 14, 15, 16, then 12 for the figures. `13b_find_reviews.py` is the PubMed search that found the other reviews.
The first run builds map caches in `../common/work`, which takes about 40 minutes. After that each script takes seconds to a few minutes.
