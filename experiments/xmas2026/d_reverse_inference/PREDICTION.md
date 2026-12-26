# Bet D: reverse-inference audit and linter. Prediction, written before any claim was scored

Date: 2026-12-25. At the time of writing: 120 audit papers (40 per era) + 3 held-out papers have been drawn by
seed 20261225 and parsed; the 113-concept vocabulary (`scripts/concepts.tsv`) and its term counts have been
fixed. No claim has been coded and no Bayes factor has been computed for any region or process.

## Question
When authors of a task-fMRI paper see activation in region R and infer that process P was engaged, does the
coordinate record (Neurosynth v7) support that pairing more than it supports arbitrary pairings of the
same regions with other processes that authors claim?

## Unit and score
Unit: a (region, process) claim coded from the discussion. Location: the paper's own peak(s) for that region if
the coder could match them, else a grey-matter atlas mask. Process: one of 113 concepts, each an OR of Neurosynth
abstract terms. Score: BF = P(study has a peak within 8 mm of the location | concept) / P(same | not concept),
each probability shrunk toward the location's base rate with 10 pseudo-studies; for multi-peak or mask locations
the probabilities are averaged over points before the ratio. The paper itself is removed from the corpus.

## Primary metric
Location-specificity AUC: the probability that a real claim's log BF exceeds the log BF of the same location paired
with a process drawn from claims made in *other* papers (null a; ties = 0.5). 0.5 = the literature's inferences
carry no location-specific information. 95% interval by bootstrap over papers.

Reported next to it: share of claims with BF >= 3 ("supported"), real vs null a; geometric mean BF, real vs
nulls (b) random concept matched on frequency, and (c) same concept at the mirrored and at a random grey-matter
location; percentile rank of the claimed concept among all 113 at the location.

## My guesses (so that surprise can be measured)
AUC 0.70. BF >= 3: 20% real vs 7% shuffled. Geometric mean BF about 1.6. No detectable trend across eras
(difference in AUC between first and last era under 0.05). Unmappable processes about 15%.

## How each outcome will be read
- AUC <= 0.60: the inferences carry little location-specific information. AUC >= 0.80: authors are much better
  calibrated than critics assume. Between: modest.
- Verdict "won" needs all of: interval half-width on AUC <= 0.08; instrument check passed; coding check passed.
- Instrument check (positive control): 28 textbook region-process pairs (list fixed in `scripts/textbook_pairs.tsv`
  before scoring) must beat the same shuffling at AUC >= 0.85. Below that, the score cannot adjudicate claims and
  the bet is killed whatever the claims look like.
- Coding check: independent blind double-coding of 24 papers. Claim-detection F1 >= 0.60 and same region and same or
  sibling process on >= 70% of matched claims. Detection F1 < 0.50 kills the linter (its LLM step is not
  reproducible) and demotes the audit to exploratory.
- Under 50% of claims mappable to a concept kills the approach.

## Nulls and leaks I will test
1. Domain leak: a reward paper reports striatum and claims reward. Shuffle processes only within the same broad
   domain (affect, reward, executive, ...) to see whether anything finer than domain fit survives.
2. Vocabulary circularity: corpus abstracts contain earlier authors' reverse inferences. Compare BF from studies
   published up to the claiming paper's year with BF from later studies.
3. Reporting volume: concepts whose papers report many peaks look "supported" everywhere. Recompute BF stratified by
   the number of peaks per study.
4. Tagging choice: repeat with LDA topics in place of terms, and with 6 and 10 mm radii.
5. Matched peak vs atlas mask: report both separately.
6. Regional base rate: show results by how often the location is active in the corpus.

## Additions (2026-12-25, after the positive control was run, before any claim file was opened)
- Positive control: AUC 0.964 (0.93 to 0.99), so the instrument check passed. Geometric mean BF of textbook pairs is only
  2.7 and just 43% of them reach BF >= 3, so "BF >= 3" is a harsh bar for this corpus. I keep it as pre-stated and add
  verdict classes for the linter, fixed now:
  SUPPORTED = BF >= 2, lower 95% bound of BF above 1, and concept ranks in the top 10% of 113 at the location;
  WEAK = lower bound above 1 but not SUPPORTED; NOT SUPPORTED = lower bound at or below 1.
- The within-domain shuffle is reported right beside the headline AUC (requested by the coordinator). Because small
  domains produce many same-concept ties, both AUCs are also given over differing concepts only.

## Deviations (2026-12-25, decided after reading 50 claims for coding quality, before any claim was scored)
- Matched peaks lying more than 15 mm outside the atlas mask of the claimed region are dropped, and the mask is used if none
  remains. Reason: tables contain sign errors (a fusiform peak at y = +52) and very wide clusters, and one table was misparsed.
  Results with every matched peak kept as printed are reported as a sensitivity check.
- Added at the coordinator's request, after coders reported uneven claim counts: AUC with equal weight per paper, AUC without
  `implied` glosses, and AUC without claims whose process shares a domain with the task's designed process.
- The double-coding check turned out to measure the consistency of one model with itself (F1 0.91), so it cannot show that claims
  are correct. A 50-claim reading against the text was added as a rough validity check.
- Only aggregates are published. No claim-level table is committed, not even an anonymous one.
- Tool verdicts gained a specificity test (NOT SPECIFIC = a process from another domain scores as high) and a NOT TESTABLE class
  for claims resting on absent activity. This followed feedback from the tool demo on 3 held-out papers and was coded while the
  audit was still being scored, before its results were read. The audit keeps the verdict classes fixed above; the tool's own
  classes are reported separately in `tables/tool_calibration.json`.
