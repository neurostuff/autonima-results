# Prediction, written before any reliability or ceiling was computed

Written 2026-12-25. Known at this point: the published r2 of the 27 scored targets (mean about 0.57), the
number of expert papers, pipeline papers and shared papers per target (counts only), and the lab's retest
r2 values. Not known: any split-half, any resampled map, any refit from this folder.

## Question
If a second expert team had run the same review, sharing the same number of papers with the first team as
the pipeline did and adding the same number of other, equally relevant papers, what r2 with the first
team's map would it get? Is the pipeline already there?

## Definitions
- Unit of resampling: the paper (PMID), never the contrast.
- E = expert papers of a target; k = papers the pipeline shares with E; a = papers it adds.
- **Ceiling C(k, a)** = expected r2 (raw z, in brain) between the map of E and the map of a replicate that
  contains k papers of E, *with the expert's own contrasts and coordinates*, plus a fresh papers drawn from
  the literature E was drawn from. Keeping the expert's coding for shared papers makes C an upper bound on a
  real second team, so observed / C is a deliberately conservative score.
- C0 = the same with k = 0 (every paper of the replicate fresh). Reported as the low end of the ceiling.
- **Normalized performance NP = observed r2 / C(k, a).**

## Estimator, fixed now
Three ways to get fresh papers, all reported:
1. *Split truth / literature* (primary): E is split at random; one part plays the first team, the other part
   is the literature the replicate draws fresh papers from. No paper is used twice, so no circularity, but
   the sets are smaller than the real ones, so the result must be extrapolated to full size with a
   one-parameter signal/noise model (Spearman-Brown generalised to unequal sizes and shared papers).
2. *Bootstrap* fresh papers from E with replacement: they are in E already, so this is biased up (upper bound).
3. *Foreign literature*: fresh papers from other projects (lower bound, "irrelevant additions").
The extrapolation is trusted only if, on large targets subsampled down, the model fitted at small sizes
predicts r2 at sizes it did not see with a mean absolute error <= 0.03.

## Primary number and what decides it
Pooled NP = mean observed r2 / mean C over the 27 targets, 95% interval from resampling projects and
delete-a-group jackknife noise over papers.

- **"The benchmark is the limit" wins** if pooled NP >= 0.90 and its lower bound >= 0.80.
- **Killed ("there is real room")** if C > 0.9 in at least 14 of 27 targets, or pooled NP < 0.80 with upper
  bound < 0.90.
- Otherwise inconclusive.

## Nulls and leak checks
- Synthetic second team: replicates built inside large expert sets at the real k/a proportions must score
  NP = 1.00 +/- 0.05. If they do not, the estimator is broken.
- Wrong target: other projects' expert maps scored the same way. This is the floor of NP; an NP of 0.7 means
  little if a wrong topic gets 0.5.
- Search-only baselines scored the same way (their k and a differ, so their ceilings do).
- Contamination curve: replace a share of fresh papers by papers from other projects and find what share of
  irrelevant papers would produce the observed NP.
- Circularity-free check: the map of only the papers the pipeline *added* (none in E) against E, compared with
  what the same number of fresh expert-grade papers would score.
- Benchmark-tuned runs were iterated on error reports; NP is repeated on the untuned tier.

## Saturation
Report N at which the cumulative map (publication order, and random order) reaches r2 0.9 to the final map,
and, because that is a part-whole correlation, also N50 and N80: the number of papers at which two
*independent* reviews would agree at r2 0.5 and 0.8. A rule of thumb in N is usable if the N50 of targets lie
within a factor of 2 of their median in at least 80% of targets.

## Multiverse
Descriptive. Runs that are given the expert's paper list are not independent specifications and are excluded
from the primary count.

## My forecast, for calibration
Mean C about 0.77; fewer than 14 targets above 0.9; pooled NP about 0.74 (range 0.62 to 0.85), i.e. the claim
"the benchmark is the limit" fails, though large targets have high ceilings and small ones low. N50 about 35
papers. Wrong-target NP about 0.25. About half of expert significant voxels robust, a quarter fragile. The
added papers alone will score clearly below fresh expert-grade papers (true correlation 0.8 to 0.9).

## Deviations (added later; nothing above was edited)

**2026-12-25 21:52 UTC, before computing any of the comparisons below.** The brief (and the paper) assume no
second expert team exists. While looking for real values of the overlap f, I found that neurometabench's `raw/`
folder holds coordinate files of three *other* published meta-analyses that ask (nearly) the same question as a
benchmark target. I am adding them as a direct human-versus-human check of the ceiling, with these definitions
fixed in advance:
- working memory: Owen 2005 (n-back, all experiments) against Niendam 2012 `working_memory`. Different teams;
  Owen's question is narrower (n-back only) and both drew on BrainMap.
- smoking VBM: Sutherland 2016 (non-smokers > smokers) against Hill-Bowen 2022 `nicotine`. Overlapping authors.
- emotion regulation: Morawetz 2020 dataset against Morawetz 2022, same lead author, for
  `decrease` (goal decr; contrasts task>emotion, task>baseline, task>task), `increase` (goal incr, same contrasts)
  and `maintain` (goal maintain; emotion>baseline, emotion>task).
Each is scored as the pipeline is: r2, its own k and a, its own ceiling, NP. Papers are matched on first author and
year, checked on coordinates.

Also added as exploratory, not part of the decision: how well the pipeline map, against the expert map itself,
predicts the expert papers the pipeline did NOT use (held-out expert papers, no shared noise).
