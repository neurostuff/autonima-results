# Bet F, "The audit budget": can 20 well-chosen checks stand in for checking everything?

**Verdict against the thresholds in PREDICTION.md: in between. And the score those thresholds use turned out to be
circular, which matters more than the verdict.**

1. **Auditing was not shown to improve a map.** The planned score compares the audited map with the map made from the
   experts' list, and an audit replaces the pipeline's list with the experts' list. When no paper is allowed on both
   sides, the gain disappears. Agreement falls from 0.248 to 0.170 with half the expert papers held out, and from
   0.112 to 0.095 (change -0.017 [-0.037, +0.002]) with a tenth held out. The fall comes from the audited map being
   smaller, not from worse choices.
2. **On that test, 20 checks by either rule do worse than 20 random ones** (-0.023 and -0.014, against -0.002).
3. **By the planned score, 20 checks buy about a quarter.** Ranking studies by (change in the map if the decision is
   wrong) x (chance it is wrong) recovers 28% [13, 51] of what checking every study recovers. Checking the studies with
   the most foci recovers 22% [11, 39]. The gap, +5 points [-1, +12], is not reliable. Both beat "check the
   low-confidence ones first" (5% [1, 14]). In the replication those gaps are similar (20 and 14 points) but their
   intervals touch zero, and they are not reliable when only decisions the experts demonstrably made are counted.

![Audit budget](figures/audit_budget.png)

*a: share of the full audit's gain, planned score. b: the same at 20 checks, by size of map. c: change in r2 by the
planned score (grey) and with no paper on both sides (blue, half the expert papers held out). The blue drop is mostly map size.*

Setup: nine reviews, 31 maps, first-pass ("initial") runs. A check sets one study's contribution to one map to what
the experts have. Averages are over maps; brackets are 95% intervals from resampling reviews. The "untuned" runs are
a replication, but four of the nine reviews are the same run in both sets, so it is only partly independent.

## The two rules side by side

| | influence x P(error) | most foci first |
|---|---|---|
| What it needs | a refit per study, and an error model trained on past reviews | a count of the foci selected or on file |
| **Planned score**, share of the full gain at 20 checks | | |
| initial | 27.6% [12.9, 50.7] | 22.3% [10.9, 39.4] |
| untuned | 26.2% [4.8, 51.6] | 20.7% [4.7, 40.8] |
| initial, only decisions the experts demonstrably made | 24.9% [6.7, 47.1] | 21.2% [3.2, 40.9] |
| untuned, only decisions the experts demonstrably made | 19.5% [-4.0, 44.3] | 19.1% [-2.1, 40.1] |
| at 50 / 100 checks (initial) | 36% / 61% | 41% / 58% |
| minus low confidence first (initial) | +22 [8, 43] | +17 [5, 32] |
| same, untuned | +20 [0, 43] | +14 [-1, 33] |
| minus random picks among studies in the map (initial) | +15 [10, 22] | +10 [5, 15] |
| same, untuned | +11 [-1, 23] | +5 [-1, 13] |
| maps of 40 studies or fewer (8 maps, 4 reviews) | 60% | 44% |
| maps of more than 40 studies (19 maps) | 14% | 13% |
| maps made worse by 20 checks | 23% | 23% |
| **No shared papers**, change in r2 at 20 checks | | |
| initial | -0.023 [-0.034, -0.015] | -0.014 [-0.021, -0.009] |
| untuned | -0.027 [-0.039, -0.014] | -0.015 [-0.023, -0.005] |
| initial, only decisions the experts demonstrably made | -0.002 [-0.004, +0.001] | -0.001 [-0.004, +0.004] |
| untuned, only decisions the experts demonstrably made | -0.007 [-0.013, 0.000] | -0.003 [-0.006, +0.001] |
| *for comparison, 20 random checks:* initial / untuned | -0.002 / -0.005 | |

**Could the lab ship "most foci first" tomorrow?** As a list of what a map leans on, yes. It needs no model. In the 25 maps
with more than 20 studies, its top 20 share 82% with the 20 most influential studies (31% by chance), and removing them
changes the map about twice as much as removing 20 random ones (0.38 against 0.18). As a way to improve a map in 20
checks, no: neither rule passes the test with no shared papers. In small maps the influence rule did better on the planned
score, by 16 points [9, 27], but that rests on four reviews (a t interval gives about [2, 33]) and the cut at 40 studies
was chosen after seeing the data.

The version of the rule in the script, foci among in-map studies only, scores 22% (initial) and 23% (untuned).

## Why the planned score misleads

Checking everything raises r2 to the expert map from 0.454 to 0.685 (+0.231 [0.12, 0.35]). But the audited map is
then built from many of the same papers as the map it is compared with.

**The test** (`15_disjoint.py`; ten random splits per map). The reference is the expert map from a random half of the
expert papers. Those papers are removed from the pipeline's map before and after the audit.

| r2 with held-out expert papers | initial | untuned |
|---|---|---|
| pipeline's map, before | 0.248 | 0.269 |
| after a full audit | 0.170 | 0.173 |
| the experts' own other half | 0.235 | 0.234 |
| same number of the run's unselected analyses | 0.160 | 0.157 |
| before, cut at random to the audited map's size | 0.127 | 0.136 |
| full audit minus before | -0.078 [-0.126, -0.025] | -0.097 [-0.141, -0.050] |
| same, generic activation pattern removed | -0.068 [-0.115, -0.018] | -0.081 [-0.127, -0.035] |
| full audit, only decisions the experts demonstrably made | +0.007 [-0.007, +0.024] | -0.008 [-0.022, +0.006] |
| only adding what was missed | +0.017 [0.007, 0.031] | +0.008 [0.004, 0.013] |

- **The audit makes the map smaller**: from 242 analyses to 41 on average (initial), because under the main definition
  a study the experts do not list is "wrong", including studies they may never have seen.
- **Each study kept is worth more.** At equal size the audited map beats the unaudited one by 0.043 [0.021, 0.063].
  The "wrong" studies are weaker one by one, but together they help more than they hurt.
- **How big the fall looks depends on the split.** Holding out half the expert papers also halves what an audit can add,
  but not what it removes. The experts' own other half scores no better than the pipeline (0.235 against 0.248), so
  there was little room for a gain. Holding out a tenth, the fall is -0.017 [-0.037, +0.002] (initial) and -0.024
  [-0.040, -0.011] (untuned).
- **Most "wrong" studies were never demonstrably seen by the experts** (about 67%). Removing those costs the map as much as
  removing the same number at random (-0.089 against -0.086). So they carry signal like the rest of the pipeline's
  papers. Whether they meet the review's criteria is a question only a reader can answer.
- **It is not just generic activation.** Maps of the same size built from off-topic analyses do worse, and the result
  survives removing the generic pattern.
- **Six of 31 maps did improve** (initial): drug cues, all four dementia maps and, barely, emotion "maintain". In the
  dementia maps the pipeline's map was no better than off-topic analyses to begin with. In the untuned runs only one
  map of 31 improved, so this did not replicate.

The defensible claim: *an audit makes the paper list match the experts' list; it was not shown to make the map better.*

## Other results (all on the planned score unless stated)

- **Stated confidence.** No run records any confidence for analysis-level decisions. Full-text confidence does flag
  eligibility errors among papers the experts saw (AUC 0.82 [0.70, 0.92]), but those are not the decisions that move
  the map.
- **Checking single analyses instead of studies.** Influence x P(error) fails there (-1%); most foci gets 14%
  [3, 33] at 20 checks. A full analysis-level audit is worth +0.129 r2.
- **Effort.** *Assumed, not measured:* 6 minutes per study, 1 minute per analysis label. Two hours on 20 studies gives
  +0.062 r2 (influence x P) or +0.053 (foci); 1 h 40 on 100 labels gives +0.054 or +0.053. No clear winner.
- **Stopping rule: killed.** The sentence "even if 20% of the unchecked are wrong, the map stays above r2 X" held in
  7 of the 23 maps where at most 20% of the rest were wrong (30%; 66% counting only decisions the experts demonstrably made).
  The bar was 85%. The check as first written, at the true error rate, held in 4 of 31 maps. Errors are not spread
  evenly: about 79% of studies in a map are "wrong" under the main definition, against 2-12% of the rest.
- **A weaker replacement.** Check 10 random studies in the map and 10 outside, and bound each group separately. This
  held in 95% [91, 98] of simulated cases, but in only 74% [61, 88] at the real error load, and the bound is loose
  (median 0.59). Twenty clean checks do not certify a map: the worst such case had a true r2 of 0.29.
- **Withdrawn.** Midway it looked as if the gain came from adding what the pipeline missed (+0.131) and not from
  removing false inclusions (-0.003). Most of that was the same circularity: missed analyses that are in the reference
  add +0.096, those that are not add +0.009 (untuned -0.001).

## Strongest arguments against the main finding

1. The test with no shared papers may reward size. The audited map has a sixth of the analyses, and small maps are
   noisy. The equal-size comparison favours the audited map.
2. The loss exists only under the definition "not in the expert list = wrong". Counting only decisions the experts
   demonstrably made, the effect is zero, not negative. "Auditing does not help" is firmer than "auditing hurts".
3. The reference is half an expert list, itself noisy, and the experts' own half does no better than the pipeline. A
   real but small improvement could be missed.
4. It was designed after the main result was seen (dated entries in PREDICTION.md), as were the map-size split and the
   leak test. There are only nine reviews.
5. "Agrees with held-out expert papers" is not the same as "is right". A review may want strict criteria for reasons
   no map comparison can see.

## Not done or not verified

- Nobody checked anything: a "check" copies the expert answer, so human error and human timing are absent.
- Analysis-level curves for the strict definition (stopped to free the machine) and for the untuned runs.
- The stopping rule on the untuned runs; the analysis-level audit in the test with no shared papers.
- Whether two runs disagreeing predicts an error. Only summary files of the retest runs are on disk.
- About 13 follow-up rankings were tried. One ("signed") beat most-foci by 4.6 points [0, 9.8], short of the bar set
  for it, and no correction for multiple tries was made.
- The script was tried on one map (emotion regulation, "increase"). Its region names and masks were checked, but
  nobody has used it for a real audit.

## The script

    python scripts/audit_queue.py studyset.json annotation.json COLUMN --confidence fulltext_screening_results.json --top 20

It lists studies by foci (default) or by influence (`--rank influence`), with a reason for each, and names 10 + 10
random studies for the weaker bound. It needs numpy, scipy and nibabel, plus a mask and atlas (taken from NiMARE if
installed). Its help text carries the warning above.

## Rerunning

From `scripts/`, one process, with `../../common/build_libs.py` already run. `work/` is not in git and is rebuilt by
these steps. Slow steps are marked; the rest take under a minute or so.

    01_decisions.py ; 02_check_engine.py
    for each tier (initial, untuned):  03_items.py TIER ; 04_perror.py TIER
    05_curves.py TIER study|analysis lenient|strict|window      (minutes each, resumable)
    06_summary.py ; 10_robustness.py
    07_anatomy.py TIER ; 08_followup.py TIER lenient|strict ; 12_dice_effort.py TIER
    09_stopping.py initial lenient|strict (minutes) ; 13_stopping_calibration.py
    14_leak_split.py TIER ; 15_disjoint.py TIER (minutes) ; 11_figure.py

In the files, `lenient` means "not in the expert list = wrong", `strict` counts only decisions the experts
demonstrably made, and `window` believes an expert "no" only within the years the expert papers span.

Checks on the engine: the fast refit equals a full refit (largest error 1e-13 over 93 cases); starting r2 equals the
lab's own table for all 31 maps; of 260 saved study matches in five reviews, 253 are found and 248 match the same expert analysis.

## Independent check

A separate agent wrote its own version before seeing any result. The usual score went from 0.454 to 0.686 with a full audit (ours: 0.454 to
0.685), and the version with no shared papers fell from 0.252 to 0.186 (ours: 0.248 to 0.170). At equal size the audited map was better by 0.030
(ours: 0.043). It confirmed that the planned score is circular, showed that the size of the fall depends on the split and on map size, and pointed out that
random checks do better than either rule on the fair test. Those corrections are above. Two gaps it found remain:

- The shares in the first table cover 27 maps from 8 reviews. All four executive-function maps are left out, because there checking everything lowers
  even the planned score.
- The pooled ratios promised in `PREDICTION.md` are 27% and 23%, close to the averages reported here.

It did not refit the error model or check the analysis-level audits, the effort figures or the script on real files.
