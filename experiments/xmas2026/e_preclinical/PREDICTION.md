# Bet E: predictions, written before any outcome was looked at

Written 2026-12-25 (UTC), before drawing a paper sample, before choosing a benchmark, before any extraction.

## Question
Do the results of rodent behavioural papers live in tables (group, dose, n, mean, spread), where a table-reading
pipeline could use them? If not, can a model
recover the numbers from figures well enough to feed a meta-analysis, and does it pick the comparisons a
human reviewer picks?
(The wording of this section was edited on 2026-12-26. The question, measures and thresholds are unchanged.)

## Part 1: where the numbers are
Unit: one primary behavioural outcome per paper (the named stratum assay; first experiment that reports it).
Sample: ~60 PMC open-access rodent papers, random seed fixed, equal strata by assay.
- **Premise is TRUE** if >= 50% of papers give mean + dispersion + n for the primary behavioural outcome in a table.
- **Premise is FALSE** if the 95% interval for that share lies entirely below 50%.
- My guess: table 10%, text 10%, figure only 70%, supplement 5%, not at all 5%.
- My guess for dispersion labels: SEM 80%, SD 12%, unstated 8%. Exact n for the plotted groups: 50%; range or
  minimum only: 35%; absent: 15%.
Null: the assay label must not decide the answer. Report the shares by stratum.

## Part 3: blind extraction against human values
Unit: a treatment-vs-control comparison. Effect size: Hedges g, computed by one script from extracted
mean, dispersion and n for my numbers and (from means where the benchmark has them) for theirs.
**Primary metric**: Lin's concordance correlation (CCC) between my g and the human g, one comparison per
paper first, bootstrap over papers.
- **Success**: CCC >= 0.85 and >= 70% of attempted comparisons recoverable.
- **Kill**: CCC < 0.70 on what is recovered, or < 30% recoverable by any route.
- In between: inconclusive, report as such.
Secondary: median |difference in g|; sign agreement; CCC of raw means; table/text vs figure separately;
pooled random-effects estimate, mine vs theirs, on the same studies; test-retest on ~20%.
My guess: CCC 0.85 from figures, 0.95 from tables/text; median |dg| 0.15; sign agreement 97%.

### Nulls and baselines that must be beaten
1. Shuffled pairing: my g of paper i against human g of paper j (1,000 permutations). Expected CCC 0.
2. Predict-the-pooled-mean: every comparison gets the human pooled g. Its median |dg| is the number a
   lazy extractor would achieve; mine must be well under it.
3. Wrong-target control: my g for a different comparison in the same paper. If that agrees with the human value
   nearly as well, the instrument is reading "this paper has a big effect", not the comparison.

### Leaks to check
- The comparison description must not carry the direction or size of effect. Benchmark outcome columns are
  sealed by script before I see the worksheet; I look at column names and types only.
- Model memory of the review: checked by asking whether agreement is as good on small, non-significant,
  unremarkable comparisons as on large ones, and by keeping cell text / pixel coordinates for every number.
- Benchmarks that converted SEM to SD wrongly will disagree with me for their own reasons: disagreements over 0.5 g
  are adjudicated by going back to the paper, AFTER the scores are locked, and reported separately. The headline
  is the unadjudicated number.

## Part 4: comparison-level selection
For each paper, before seeing the benchmark's comparison, list all candidate comparisons that satisfy the review's
own published criteria, choose the one(s) those criteria and stated decision rules imply, and lock it. Then compare.
- Baseline: picking uniformly at random among the candidates (mean of 1/k).
- Success: match rate whose 95% interval excludes the random baseline, and >= 70% match on papers with a real choice.
- My guess: a real choice in 80% of papers; match 60%, against a random baseline of ~30%.

## What would change the lab's plan
- Table premise true: go, reuse the pipeline.
- Premise false, figures work: go, but the roadmap needs a figure reader first, and the pipeline does not transfer.
- Premise false, figures fail: no-go.
