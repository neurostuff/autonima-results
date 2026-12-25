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
