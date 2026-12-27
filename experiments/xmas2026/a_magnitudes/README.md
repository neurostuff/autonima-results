# Bet A, "Magnitudes": can tables in ordinary papers rebuild ENIGMA?

**Question.** ENIGMA measures scans from thousands of people the same way at many sites, pools the results and reports an effect size (Cohen's d, patients minus controls) for each brain
region. Can the same map be rebuilt from numbers already printed in open-access papers (mean, SD, n, t, F, p), which nobody pools across regions?

![Pooled literature effects against ENIGMA](figures/magnitudes.png)

## Verdict

**Won by the thresholds written in advance, for schizophrenia. Two limits come with it.** The pooled literature effects correlate with ENIGMA's at
**r = 0.81 across 82 regions** (95% bootstrap interval 0.50 to 0.83; jackknife 0.65 to 0.90; 95th percentile with shuffled region labels 0.39). All three
written conditions hold: all regions r >= 0.6 with lower bound > 0.3; cortex r = 0.69, above its shuffled-label limit of 0.27; hippocampus g = -0.56 left and
-0.52 right, both intervals excluding zero. **Limit 1:** without the 29 papers from sites that also contributed to ENIGMA, r falls to 0.72 [0.11, 0.79]. That
lower bound would not have met the written threshold. **Limit 2:** in cortex, ENIGMA's *bipolar* profile fits the pooled map better than its schizophrenia
profile does (0.78 against 0.69). The strong result is subcortical (r = 0.98), though ENIGMA's OCD profile fits almost as well there (0.95). Six cohorts that print the whole
atlas carry 92% of the cortical weight.

Parkinson's meets its written criteria, but those criteria were too easy. I count it as **inconclusive** (below).

## Main numbers, schizophrenia

72 papers in 55 cohort groups: about 4,000 patients and 4,800 controls, counting linked cohorts once (4,828 and 5,540 if every paper is summed). `g` = pooled effect, `d` = ENIGMA.

| | regions | r | bootstrap 95% | jackknife 95% | shuffled labels, 95th pct | slope of g on d | mean error |
|---|---|---|---|---|---|---|---|
| Subcortical volume | 14 | 0.984 | 0.93 to 0.99 | 0.94 to 0.996 | 0.66 | 1.12 | -0.06 |
| Cortical thickness | 68 | 0.688 | 0.35 to 0.70 | 0.56 to 0.78 | 0.27 (rotating the cortex: 0.30, p = 0.001) | 1.02 | +0.01 |
| **All (headline)** | 82 | **0.807** | 0.50 to 0.83 | 0.65 to 0.90 | 0.39 | 0.97 | 0.00 |

**Why the bootstrap intervals are lopsided.** The estimate sits near the top of its interval because every resample leaves out about a third of the cohorts
and counts others twice. That adds noise to each region, and noise pulls a correlation down: the median resample gives 0.62 in cortex, not 0.69. The
percentile interval is therefore shifted low. The jackknife (leave one cohort group out) is much less shifted, but with only ten groups in cortex it is
itself rough. A bias-corrected bootstrap was tried and is unusable in cortex (upper limit 0.997). `tables/intervals_scz.json` has all versions.
In the checker's simulations the percentile interval contained the true value only 21 to 56% of the time and always missed low; the jackknife did so 87 to 89% of
the time. Read the percentile interval as the test written in advance and the jackknife as the better estimate.

**How good can this get?** COCORO, a large Japanese analysis of raw scans, agrees with ENIGMA at r = 0.98 (subcortical), 0.80 (cortex) and 0.91 (all). So
the literature is at the ceiling for subcortex and below it for cortex. Scored against COCORO instead of ENIGMA, the literature gives 0.97, 0.70 and 0.81
(0.78 for all regions once Japanese sites are left out of the pool).

**What the cortical number does not mean.** The average error per cortical region is 0.084. Giving every cortical region ENIGMA's mean (-0.31) would give
0.078. The cortical *ordering* and *average level* are recovered; single regional values are not yet better than one number for the whole cortex. In
subcortex the error is 0.063, against 0.198 for one number.

## Is it schizophrenia, or just "patients"? (pre-registered)

Correlation of the pooled schizophrenia map with each ENIGMA profile, same regions:

| | schizophrenia | bipolar | OCD | depression | mean of the other ten | rank of schizophrenia (of 11) |
|---|---|---|---|---|---|---|
| Subcortical (antisocial: 0.93) | **0.98** | 0.86 | 0.95 | 0.85 | 0.59 | 1 |
| Cortical | 0.69 | **0.78** | 0.50 | 0.42 | 0.36 | 2 |
| All | **0.81** | 0.76 | 0.70 | 0.50 | 0.37 | 1 |

- The prediction (rank 1 to 3) holds. The generic-patient profile does not explain the result: schizophrenia leads it by 0.44 [0.08, 0.62] over all
  regions, and by 0.33 [-0.05, 0.50] in cortex, where the interval includes zero. Without ENIGMA sites the all-region lead also includes zero [-0.24, 0.44].
- **Schizophrenia is not separated from bipolar disorder.** The difference is 0.05 [-0.03, 0.14] over all regions and **-0.09 [-0.14, -0.005] in cortex**, in
  favour of bipolar. ENIGMA's own two cortical profiles correlate at 0.77, but that is not a full excuse: COCORO's raw data does pick
  schizophrenia over bipolar in cortex (0.80 against 0.71). Read the cortical map as "psychosis or severe mental illness", not as schizophrenia.
- In subcortex, schizophrenia is clearly ahead of bipolar (0.98 against 0.86) but barely ahead of OCD (difference 0.04 [0.005, 0.07]). Without ENIGMA sites that
  lead includes zero (0.03 [-0.02, 0.06]). So the subcortical match is strong, but it is not proof that the map is specific to schizophrenia.

Full list: `tables/specificity_scz.csv`.

## The coordinate map missed these regions; the tables have them

The lab's 115-study coordinate map (MKDA) is compared on the 18 regions it was scored on (figure, panel B; `tables/mkda_contrast.csv`).

- Nine regions had under 2% significant voxels: hippocampus, both fusiform, both inferior temporal, left middle temporal, both superior temporal, left
  superior frontal. **All nine have a pooled effect whose interval excludes zero**, from -0.36 to -0.56. But so do 53 of 68 cortical regions, so
  "detected" is weak evidence alone. The position in the ranking says more.
- Hippocampus ranks first of 7 subcortical structures (predicted first or second). Fusiform and inferior temporal rank 8, 14, 15 and 22 of 68, inside the
  most-reduced third as predicted; the last one only just.
- Across the six subcortical structures the magnitudes follow ENIGMA's order (rank correlation 0.99) and the coordinate map does not (-0.06).
- Among ENIGMA's 12 largest cortical effects, which are all of similar size, the magnitudes do **not** reproduce the order (0.03).
- The reverse miss: insula is the coordinate map's best cortical region, and the tables put it only 37th (right) and 49th (left) of 68.

## Threats, in order of importance

`tables/sensitivity_scz.csv` has every run.

| run | papers | subcortical r | cortical r | all r [bootstrap 95%] |
|---|---|---|---|---|
| Primary | 72 | 0.98 | 0.69 | 0.81 [0.49, 0.83] |
| **Without sites that contributed to ENIGMA** (corrected) | 43 | 0.97 | **0.62 [0.10, 0.71]** | **0.72 [0.11, 0.79]** |
| Also without any paper sharing an author with ENIGMA | 34 | 0.98 | 0.61 [0.12, 0.71] | 0.72 [0.16, 0.80] |
| Without caudate, putamen and pallidum | 72 | | | 0.69 [0.34, 0.70] |
| **A-priori region lists only** | 53 | 0.91 | **-0.20 [-0.47, 0.19], 6 regions** | 0.92 [0.51, 0.93], 20 regions |
| Complete tables only | 21 | 0.99 | 0.67 | 0.79 [0.44, 0.82] |
| Signs from printed means only | 64 | 0.99 | 0.68 | 0.81 [0.45, 0.84] |
| No plausibility filter | 71 | 0.98 | 0.71 | 0.81 [0.49, 0.83] |
| Without PMC8896343 (prints ENIGMA values) | 71 | 0.98 | 0.69 | 0.80 [0.49, 0.83] |
| Without region lists chosen from ENIGMA | 66 | 0.98 | 0.66 | 0.79 [0.42, 0.82] |
| No ENIGMA sites, no ENIGMA-chosen regions, signs from means | 37 | 0.96 | 0.64 | 0.71 [0.12, 0.81] |

(These runs use 1,000 resamples, the headline 2,000, hence 0.49 against 0.50. The second, third and fourth rows come from the independent check.)

1. **Shared participants with ENIGMA.** 29 of the 72 papers come from sites or datasets named in ENIGMA's two schizophrenia papers. (We first counted 28; the checker found that
   PMC3413315 is a Washington University and Northwestern cohort. `tables/sensitivity_scz.csv` still holds the uncorrected run: 0.70 [0.15, 0.77].) Some of the agreement may be the
   same scans counted twice. Without them the subcortical result stands (0.97; jackknife 0.88 to 0.995). The cortical one drops to 0.62 [0.10, 0.71]
   on five cohort groups; bipolar still fits better (0.72), and the lead over the generic profile disappears (-0.31 to 0.32). The tag is by site
   name, so it can be wrong both ways. **Remaining overlap cannot be excluded.**
2. **Few cortical tables.** Only six cohorts print (nearly) the whole atlas. From a-priori lists alone, only six cortical regions have three or more cohorts, and there the
   agreement is absent (-0.20). The cortical result comes from the complete tables.
3. **Selective tables.** Tables showing only significant regions print a mean absolute effect of 0.68. Unselected papers average 0.44 one by one, and 0.28 once
   pooled, for the same regions. They are kept out of the primary analysis.
4. **Small studies.** Hippocampus is -0.65 in studies under 100 people and -0.49 in larger ones, against ENIGMA's -0.43.
5. **A sample size that does not add up.** The largest cortical cohort (PMC12512609) gives 160 patients and 150 controls, but its t and p values imply about 218 to 234
   people in all. The reader flagged this. Using the smaller number leaves r unchanged.
6. **The analyst was not blind.** I knew ENIGMA's values. The table readers were not told them, but one article they could
   open (PMC8896343) quotes them; the run without it is in the table above.

## How many cohorts does it take?

Random subsets, median r with ENIGMA (`tables/curve_scz.csv`). Subcortex reaches 0.90 with 2 cohorts that print nearly all structures, or about 6 cohorts of any
kind. Cortex reaches 0.51 with 2 whole-atlas cohorts and 0.65 with 5, and was still rising when tables ran out. Subsets share cohorts with the full set, so the curve is optimistic.

## Parkinson's disease

43 papers, 38 cohort groups, 3,431 patients. Subcortex only: too few unselected thickness tables to score any cortical region.

- Written criteria: |mean error| < 0.1 (got -0.056 [-0.14, 0.02]) and |g| < 0.2 for most regions (12 of 14). **Both met.**
- They were too easy. **Predicting zero everywhere has a smaller average error (0.074) than the pooled values do (0.083).**
- r = 0.68 [0.29, 0.86], below the shuffled-label limit of 0.70 (p = 0.07). ENIGMA's ADHD profile fits better (0.85). Rank 2 of 11.
- Hippocampus is clearly too large (-0.19 against -0.03); many papers study cognitively impaired subgroups.

The pooled effects are small but about twice ENIGMA's, and 8 of the 14 intervals exclude zero. This does not show that a small profile can be read region by region. No third disorder was attempted, because the rule required
the first two to work.

## How it was done

1. **Search** (`01`, `02`, `02b`): 4,491 schizophrenia and 2,136 Parkinson's articles in PubMed Central, with supplementary Word, Excel and PDF files.
2. **Table selection** (`03*`): automatic rules, then by hand from captions and headers only. Read: 132 schizophrenia tables (119 papers; 108 usable) and 86 Parkinson's tables (79 papers; 78 usable, one after re-splitting its PDF).
3. **Reading** (`scripts/WORKER_PROMPT.md`): language-model readers gave the **row and column** of each number and code read the cell, so no effect size was typed.
   Group sizes were typed and had to appear in the article. Every file passed the format check, except two flags in one paper later excluded.
4. **Second, blind reading of about 15%:** 20 schizophrenia tables, 162 of 162 effects identical. 13 Parkinson's tables, 70 of 74 identical, with 2 sign flips, all in one paper
   where the two readers chose raw and head-size-corrected volumes. Table-type labels agreed 29 of 29.
5. **Effects** (`06b`, `07`): Hedges g from means and SDs, otherwise d, t or F, exact p. Where a table prints both, g from means and g from the test statistic correlate at
   0.97 (262 rows). 84% of schizophrenia effects take their sign from printed means. Of the reader-chosen signs that could be checked against means, 147 of 152 agreed; the other five are
   covariate-adjusted t values from one paper, where the means were used.
6. **Lost numbers:** 116 of 1,588 schizophrenia rows and 235 of 1,079 Parkinson's rows gave no effect ("n.s.", no SD, corrected p only).
7. **Filter** (`09`): the same plausibility rules for every row. Removed 19 of 1,472 schizophrenia effects and 27 of 844 Parkinson's effects.
8. **Pooling** (`magpool.py`, `10`): one estimate per cohort and region, random effects (DerSimonian-Laird), regions with at least three cohorts.

## What was decided before and after seeing the answer

| when (UTC, 25 Dec) | what | evidence |
|---|---|---|
| 21:50:30 | question, metric, thresholds, null, specificity test | commit 5accd98; nothing in it was changed later, only added to |
| 22:10 to 22:21 | deviations 1 to 17: filter limits, age rule, eligibility, cohort merging, leak checks | `PREDICTION.md`, last saved 22:21:24 before the comparison |
| 22:22:07 / 22:22:13 | final filter code / final estimates | `scripts/09_clean.py`, `tables/estimates_scz.csv` |
| **22:23:15** | **first comparison with ENIGMA** | `tables/primary_scz.json`, not rerun since |
| 22:23:34 and later, and 26 Dec | extra sensitivity runs, runs without ENIGMA sites, jackknife, COCORO target, "predict zero" | exploratory; listed in `PREDICTION.md` |

I had looked at single-paper effects for quality control before fixing the filter limits, but at nothing pooled. File times are in `tables/timeline.csv`; they show only the last save.

## Independent check

A separate agent pooled the readers' raw output with its own code before seeing any result: r = 0.80 over all regions, 0.98 in subcortex and 0.69 in cortex, against our 0.81, 0.98
and 0.69. It compared 25 random rows with the source tables and found no errors. Undoing the filter, the exclusions, the re-pointed rows and the ENIGMA-chosen lists all at once gives 0.79.
The match is not just a contrast between subcortex and cortex (r = 0.81 within class), nor does it come from the hippocampus (0.80 without it), region size or thickness. The corrections it
asked for are included above. It did not check the Parkinson's rows, how many papers the search missed, or ENIGMA's supplementary list of cohorts.

## Not done, or not verified

- Papers without open-access or author-manuscript text are missing (365 schizophrenia articles had no file). Tables rejected by the automatic rules were only spot-checked.
- Four sets of rows lost to table formatting were re-pointed by me, not by a blind reader (`06b_recover.py`). Without them the headline is unchanged.
- The PPMI dataset is in both the Parkinson's papers and ENIGMA's Parkinson's sample. Dropping the two pooled PPMI papers leaves r at 0.68. Other Parkinson's overlap was
  not checked.
- Of the papers, 21 schizophrenia and 11 Parkinson's have no machine-readable age row, so a large age gap could have been missed.
- Pooling tables that print means without SDs, using borrowed SDs, was announced and not done.
- The coordinate-map percentages are copied from `experiments/README.md`; the map itself was not rerun.

## Re-running

`work/` (article files, reader output) is not in the repository. From the tables that are, this reproduces everything after reading:
`python scripts/09_clean.py scz; python scripts/10_primary.py scz; python scripts/11_sensitivity.py scz; python scripts/12_specificity.py scz`, the same with `pd`, then
`14_extra_checks.py` and `15_figure.py`. Two parts need `work/`: the cortex rotation in `12` (ENIGMA toolbox surfaces) and `13_reference_curve_contrast.py` (COCORO tables).
Rerunning `10` for schizophrenia overwrites the file whose time marks the first comparison.
