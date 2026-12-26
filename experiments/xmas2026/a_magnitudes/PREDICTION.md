# Prediction (written 2026-12-25, before any literature table was read)

What I had already seen when writing this: the ENIGMA schizophrenia subcortical file, the first rows of
the ENIGMA schizophrenia thickness file, the ENIGMA PD and MDD subcortical files, and the lab's
coordinate-based schizophrenia result. No published ROI table had been opened.

## Question
Can group statistics printed in ordinary open-access ROI tables be pooled into per-region effect sizes that
reproduce the ENIGMA consortium's analysis of raw data, region by region?

## Inclusion
- Original case-control paper, schizophrenia-spectrum patients (chronic, first-episode, drug-naive, mixed;
  stratum recorded) vs healthy controls. Clinical-high-risk, relatives, schizotypy, 22q11: excluded.
- A table with at least one regional grey-matter **volume** for a FreeSurfer subcortical structure
  (accumbens, amygdala, caudate, hippocampus, pallidum, putamen, thalamus) or regional cortical
  **thickness** for a Desikan-Killiany (DK) region, for patients vs controls, from which g can be computed
  (mean/SD/n, or t, F(1,df), exact p, or d, with direction).
- Volumes from other automated or manual segmentation: accepted for subcortical, flagged (`method`).
- Destrieux/HCP/other parcels: only if the region name maps one-to-one onto a DK region; flagged.
- Excluded: ENIGMA consortium papers, papers whose table reproduces ENIGMA values, reviews/meta-analyses,
  machine-learning papers printing no group statistics, subfield/subnucleus tables (no whole structure).
- Lateral ventricles are NOT scored (they would inflate r cheaply).

## Table completeness, assigned per table before computing effects
- `complete`: every region of an atlas/structure set, regardless of significance.
- `apriori`: a region list fixed in advance, non-significant results printed.
- `sigonly`: regions appear because they were significant.
**Primary set = complete + apriori** ("unselected"). `sigonly` analysed separately; inflation is quantified.

## Estimation
Hedges g (patients minus controls; negative = smaller in patients). Means/SDs first, then reported d, then
t/F, then exact p. Several patient subgroups vs the same controls, or repeated tables: averaged within
cohort-region-hemisphere. Papers sharing a cohort: one paper per cohort for each region (largest n).
A both-hemispheres value is assigned to L and R. Region pooled by DerSimonian-Laird random effects.
Regions with >= 3 cohorts are scored.

## Primary metric
Pearson r across hemisphere-level regions between pooled g and ENIGMA `d_icv` for schizophrenia, for
(a) 14 subcortical, (b) up to 68 cortical thickness, (c) all together. Headline = (c), always shown with (a)
and (b). 95% interval by bootstrap over cohorts.
Null: region labels shuffled within tissue class (cortical nulls also by spinning DK centroids if feasible).

| | threshold |
|---|---|
| **Success** | (c) r >= 0.6 with interval lower bound > 0.3, AND (b) r >= 0.4 and above the 95th percentile of its shuffled-label null, AND hippocampus pooled g <= -0.25 with interval excluding 0 |
| **Kill** | (c) r < 0.3, or (b) not distinguishable from shuffled labels AND (a) r < 0.5 |
| Between | inconclusive |

## Contrast with the coordinate-based map (115 studies)
MKDA recovered 0% of hippocampus, fusiform, inferior temporal, middle temporal. Prediction: magnitudes put
hippocampus first or second most reduced of 7 subcortical structures, and fusiform and inferior temporal in
the most-reduced third of cortical regions.

## Specificity
Rank of schizophrenia among all ENIGMA disorders with a case-control profile (one per disorder), by
correlation with my schizophrenia profile, on the same regions. Prediction: rank 1-3. If a generic
profile (mean of all other disorders) correlates as well as schizophrenia does, the claim shrinks to
"recovers a generic patient profile".

## Second and third disorder
Parkinson's or MDD, chosen by open-access supply. Success = pooled per-region g with |mean error| < 0.1 and
correctly small (|g| < 0.2 for most regions); correlation is expected to be weak because the true spread is
tiny. A third disorder only if the first two work.

## What I expect to go wrong
Published effects larger than ENIGMA's (slope > 1), selective tables inflating d, FreeSurfer-version and
covariate noise, few papers printing all 68 thickness values.

## Deviations and clarifications
- 2026-12-25 22:10 UTC (first typed as 22:15, which was wrong; file time 22:10:06, first reader output file 22:12:19), before any extraction output existed (only captions and headers had been read, plus 8 tables printed while testing the reader format):
  1. Search was widened to NIH author manuscripts and supplementary .docx/.xlsx/.pdf files, because complete 68-region tables live there.
  2. Two Japanese-consortium (COCORO) papers print per-region d from large multi-site raw data (PMC10914601 thickness, PMC5030462 subcortical).
     They are not ordinary ROI tables. They are kept OUT of the pool and used as an independent reference: how well does one big
     raw-data analysis agree with ENIGMA (a practical ceiling for r)?
  3. Tables printing means but no SD, SE, statistic, exact p or d cannot give g. They stay out of the primary analysis and are used
     only in a labelled sensitivity analysis that borrows the SD from the other papers.
  4. A table whose non-significant rows print only "n.s." counts as `sigonly`.
  5. Corrected p-values are not converted to effects.
  6. Second disorder: Parkinson's (more open-access case-control subcortical tables than MDD, and an ENIGMA profile that is tiny but not flat).
- 2026-12-25 22:16 UTC, after about 70 papers had been read and their per-table effects had been looked at for quality control, but BEFORE any
  effect was pooled across papers or compared with ENIGMA. Rules asked for by the coordinating agent, thresholds chosen by me without looking at ENIGMA:
  7. Automatic plausibility filter, applied to every row of every table (scripts/08_clean.py). A route (means / d / t,F / p) is refused when
     (a) `disp` is unknown, or the table's typical control CV is < 0.4 or > 2.5 times the all-paper median CV of the same regions (SE read as SD, or the
     reverse): means route refused; (b) one group's SD is > 3 times the other's; (c) patient and control means differ by > 30% (volume) or > 12% (thickness);
     (d) a thickness mean is outside 1.0-5.0 mm, or a volume, relative to that table's own scale, is outside 1/1.6-1.6 times the all-paper median for the
     structure. When the means route is refused the next printed route is used. The row is dropped when nothing is left, when two printed routes differ by > 0.5
     in g, or when |g| > 1.5. The headline is reported with and without the filter.
  8. One table per region per paper (complete before apriori before sigonly, then larger n, then first table). Patient subgroups sharing one control group are
     averaged (weights = patient n) with the shared-control covariance 1/n_control in the variance.
  9. Sign source is recorded. `means` = code compared two printed group means; `label` = a reader chose the orientation of a statistic or a direction. The
     headline is repeated on mean-signed effects only.
  10. Leak checks: headline repeated without PMC8896343 (prints ENIGMA values in its introduction) and without `apriori` tables whose region list was chosen
      because of ENIGMA findings.
  11. Age: papers whose patient and control mean ages differ by > 10 years are dropped in a sensitivity run.
- 2026-12-25 22:21 UTC, all tables now read; still nothing pooled across papers and nothing compared with ENIGMA:
  12. Item 11 made stricter: a comparison with an age gap > 10 years is dropped from the PRIMARY analysis unless the printed values are age-adjusted;
      a sensitivity run also drops the age-adjusted ones. Gaps come from the papers' own age rows (scripts/08b_ages.py), checked by hand when > 7 years;
      21 of 100 schizophrenia and 11 of 72 Parkinson's papers have no machine-readable age row and are kept unless the text shows a gap.
  13. Rounding: a means route is refused when the last printed digit is worth more than half the pooled SD (e.g. 0.5 (0.1) vs 0.5 (0.1)).
  14. Eligibility: a sample with > 20% of patients outside the schizophrenia spectrum that is not a first-episode sample is excluded
      (PMC7355174, PMC7174331; scripts/exclusions.json).
  15. Rows lost only because of table format were re-pointed by me, not by a blinded reader: hippocampus of PMC8379533, putamen of PMC4502575, right
      hemisphere of PMC5226806, all 68 thickness rows of PMC12032125 (scripts/06b_recover.py).
  16. Cohorts are de-duplicated by named dataset or scan site for all papers (tables/cohorts_*.csv). Within a region the largest n is kept among papers
      sharing any tag. The bootstrap resamples connected groups of papers that share a tag.
  17. ENIGMA-overlap tag = the scan site or dataset is named in the text or affiliations of the two ENIGMA schizophrenia papers.
- 2026-12-26 06:44 UTC, AFTER the schizophrenia result had been seen (first comparison with ENIGMA: tables/primary_scz.json, 2026-12-25 22:23:15 UTC). Primary data,
  filter and pooling code were not changed afterwards. Added after seeing it, so exploratory: jackknife and BCa intervals; every row of
  tables/sensitivity_scz.csv except filter on/off, complete tables only, signs from means, without PMC8896343, without regions chosen from ENIGMA and
  age-strict (those were announced above); the runs without ENIGMA sites (only the tag was announced); COCORO as a second target; error against
  "predict zero"; the cohorts-needed curve; the fair comparison for significant-only tables.
  Announced but not done: pooling with borrowed SDs (item 3), a third disorder.
