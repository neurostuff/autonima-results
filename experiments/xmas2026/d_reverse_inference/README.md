# Do fMRI papers' reverse inferences hold up? An audit and a linter

"We saw insula, therefore interoception" is a reverse inference. Neurosynth was built in 2011 partly to test that logic. This
experiment asks how the published literature's own reverse inferences score against it, and turns the answer into a tool.

**Answer: better than chance, well short of the textbook.** We coded 547 region-to-process claims from 112 task-fMRI papers and
could score 544. Given a claim's location, the process the authors named beat a process claimed in some other paper 69% of the time
(95% interval 65 to 73%; chance is 50%). For the 144 claims where a textbook answer exists for the region, the textbook process won 89%
of the time at the same peaks and the process the authors named won 69%. We cannot tell whether this changed between 2006 and 2026.

![Two panels. Left: real claims score 0.69 against 0.96 for textbook pairs and 0.5 for chance. Right: 7% of real claims are specifically supported, against 64% of textbook pairs and 1% of shuffled claims.](figures/reverse_inference_audit.png)

*Reading the figure: the 0.96 for textbook pairs uses whole-region masks, while most real claims use single peaks, which score lower. On
masks, real claims reach 0.72. The right panel uses the linter's rule, which was set after the audit's own rule. The audit's rule is in the table.*

## Results

| | Real claims | Shuffled claims | Textbook pairs |
|---|---|---|---|
| AUC: named process beats another at that location | **0.69** (0.65 to 0.73) | 0.50 | 0.96 (0.93 to 0.99) |
| Average (geometric mean) Bayes factor | 1.34 (1.27 to 1.43) | 1.03 | 2.67 |
| Bayes factor of 3 or more | 3.7% (2.2 to 5.2%) | 0.5% | 43% |
| "Supported" by the rule fixed before scoring | 15% (11 to 19%) | 3% | not computed |
| "Supported" by the linter's later, stricter rule | 7% (5 to 9%) | 1% | 64% |
| Median rank of the named process among 113 | 26 | 54 | 2 |

- **A claim typically moves the odds very little.** With a 50% prior, the median claim ends at 56%. Starting from how often the
  process is studied at all (median 4.6%), it ends at 6.5%.
- **Most of the signal survives the obvious artefact.** A reward paper reports striatum and claims reward, so domain fit alone could
  produce the result. Compared only with other processes from the same broad domain, the AUC is 0.63 (0.59 to 0.68), or 0.61 (0.57 to
  0.65) if ties between identical processes are kept, as they are in the headline. For claims outside the task's own domain it is 0.68
  (0.63 to 0.72). The strictest version compares each process with those the *same paper* gave to its other regions: 0.66 (0.62 to 0.71).
- **Often-repeated claims do better.** Region-process pairs claimed by three or more papers score 0.77 (0.74 to 0.81). Pairs claimed by only
  one paper score 0.61 (0.56 to 0.67).
- **Too imprecise to say whether practice changed.** AUC is 0.70, 0.69 and 0.68 for 2006 to 2012, 2013 to 2018 and 2019 to 2026. Last
  minus first is -0.02 (-0.10 to 0.08). The smallest change this sample could reliably detect is about 0.13. Recent papers were also dropped
  more often for having too few coordinates (70 of 114 screened, against 19 of 63 early ones), so the eras are not like for like.
- **Almost nobody checks.** No claim came with a base rate or a Neurosynth-style decoding, and two cited a meta-analysis. 73% had some
  citation. Cited and uncited claims scored about the same (difference -0.01, -0.08 to 0.06), as did confident and hedged ones (0.04, -0.05
  to 0.12). Neither comparison can rule out a modest difference.
- **Regions differ, with wide intervals.** Claims about striatum (0.79), medial temporal lobe (0.77) and medial prefrontal cortex (0.77)
  did best. Insula (0.63), lateral prefrontal cortex (0.61) and thalamus (0.51) did worst. See `tables/by_region_family.csv`.
- **The founding example is weak.** For anterior insula, interoception has a Bayes factor of 1.5 and ranks 10th of 113; pain ranks 1st at
  2.0. Posterior insula does better for interoception (2.4, ranked 2nd, behind pain at 3.3).

These numbers fall in the band that `PREDICTION.md` labelled "modest" before scoring. I had guessed the AUC (0.70)
correctly, and was badly wrong on how many claims would reach a Bayes factor of 3 (guessed 20%, found 4%).

## Checks that could have broken it

| Check | AUC |
|---|---|
| Random concept with a similar number of studies, same location | 0.72 (0.68 to 0.75) |
| Same process at a random grey-matter location | 0.71 (0.66 to 0.75) |
| Same process at the mirrored location (221 one-sided claims) | 0.61 (0.54 to 0.69) |
| Equal weight per paper | 0.73 (0.70 to 0.77) |
| Leaving out short glosses ("a region implicated in ...") | 0.68 (0.63 to 0.72) |
| Controlling for how many peaks a study reports | 0.68 (0.64 to 0.73) |
| Topic-model tags in place of abstract words | 0.67 (0.64 to 0.71) |
| 6 mm and 10 mm radius | 0.68 and 0.69 |
| Every claim on a region mask instead of the paper's own peak | 0.72 (0.68 to 0.75) |
| All matched peaks as printed, including implausible ones | 0.68 (0.64 to 0.71) |
| Claims from 2009 to 2014 against earlier studies, then against later ones | 0.70, then 0.68 |

Results also barely depend on how often a region is active overall (0.68, 0.71 and 0.67 from rarest to most common third).

The share of claims called "not supported" is **not** robust: 49% when scored at the papers' own peaks, 32% on region masks. A single peak
gives a wide interval, so more claims fail to clear 1. The figure uses masks for all three rows. The 7% "supported" share is the same
either way.

## How it was done

1. **Sample.** A seeded random draw from a PubMed query for open-access task-fMRI papers, 40 per era. To qualify, a paper needed a
   discussion section and at least three coordinates that code could parse. Of 242 papers screened, 111 lacked the coordinates. Three
   further papers were held out for the tool demo.
2. **Coding.** Six LLM coders read the discussions with `skill/reverse-inference-lint/codebook.md` (lightly amended since for the linter; the
   coder folders were assembled by hand). Code confirmed that all 547 quotes are verbatim. 120 papers were read, 112 were eligible, and 90 had at
   least one claim.
3. **Location.** The paper's own peak for that region where one could be matched (80% of claims), otherwise a mask built from Harvard-Oxford,
   AAL and published functional coordinates. Matched peaks more than 15 mm outside the named region were dropped (82 of 973), from
   the ones inspected mostly typos in the papers' tables, wide clusters or loose labels.
4. **Score.** Bayes factor = P(study has a peak within 8 mm | study is about the process) / P(same | study is not), over Neurosynth v7's 14,371
   studies, leaving out the paper itself. Processes are 113 groups of abstract terms (`scripts/concepts.tsv`), fixed before coding.
5. **Uncertainty.** Every interval is a bootstrap over papers, except the textbook one, which resamples the 28 pairs.

## Independent checks

- **Rebuilt from scratch.** A separate agent rebuilt the score without seeing the result, for the 438 claims with a usable peak: 0.67 (0.64
  to 0.72), the same as ours on those claims. Its Bayes factors matched ours on all 544.
- **Attacked.** Shuffling that keeps how often each region and each process is claimed gives 0.50 (highest of 1,000 runs: 0.55). Dropping
  every claim close to the task's design, title or abstract leaves 0.65 (0.60 to 0.70). Dropping any one paper gives 0.68 to 0.70, and
  dropping the ten most helpful papers gives 0.66.
- **Are the claims real?** Two blind readers on a smaller model judged 72 claims mixed with 24 planted fakes. They rejected all 24 fakes and
  called 41 claims valid, 30 borderline and 1 invalid. Clearly valid claims score 0.70 (0.62 to 0.79), so the result does not rest on the
  borderline ones.
- The checker's findings led to several changes in this README: the like-for-like textbook comparison, the rule fixed before scoring, and
  softer wording on eras, citations and confidence.

## What this cannot tell you

- **No human has checked the coding.** Two blind second coders reproduced the claims in 24 papers closely (F1 0.91, same process on 99% of
  matches). They are the same model with the same instructions, so this shows consistency, not correctness. I read 50 random claims
  against the text before scoring: 41 clearly fit the codebook, 8 were borderline and 1 was wrong. The independent readers were stricter:
  57% clearly valid, 42% borderline. Borderline mostly means the process was too close to what the task manipulated, or was a passing
  remark about the literature. All of these readers are language models.
- **Mapping noise lowers the score.** Coders found a concept for 99.5% of claims, which is suspiciously high; some fits are loose, such as
  fairness scored as "moral". Broad words such as "attention" (average Bayes factor 1.1) can never score well. Part of the gap to the
  textbook pairs is therefore the measuring instrument, not the authors.
- **The corpus shares the authors' habits.** Its tags come from abstracts, which contain earlier reverse inferences. That favours the claims,
  while mapping noise works against them. We do not know which is larger, and strong support is not proof.
- **Not supported does not mean false.** The corpus stops in 2018 and covers new or rare constructs poorly.
- **The sample is open-access papers that report coordinates.** Papers that show results only in figures are missing.
- **Textbook pairs are an easy ceiling.** They were hand-picked because they are famous, partly from this same literature.

## The linter

`skill/reverse-inference-lint/SKILL.md` lets a coding agent run it end to end. The agent finds the claims; `scripts/lint.py` scores them and
never lets the agent touch a number. For each claim it prints the quote, location, Bayes factor with interval, probability from an even prior
and from the base rate, every process that scores at least as high, and an honest rewording.

    bash scripts/00_get_atlases.sh          # once
    export NEUROSYNTH_DATA=/path/to/neurosynth-data
    python scripts/lint.py prepare --text discussion.txt --coords peaks.csv --abstract abstract.txt --out reading.txt
    #   ... the agent reads reading.txt and writes claims.json ...
    python scripts/lint.py score --reading reading.txt --claims claims.json --out report.md

| Verdict | Meaning | Real | Shuffled | Textbook |
|---|---|---|---|---|
| SUPPORTED | Bayes factor of 2 or more, top 10% here, no process from another domain scores as high | 7% | 1% | 64% |
| NOT SPECIFIC | elevated, but something of another kind explains the location as well | 59% | 33% | 32% |
| WEAK | elevated, below the bars above, no such rival | 1% | 1% | 4% |
| NOT SUPPORTED | interval reaches 1 or lower | 32% | 65% | 0% |

All shares use region masks. NOT TESTABLE (the claim rests on absent activity) and UNSCORABLE (no matching process or region) are extra
outcomes. The audit's bar of 3 was fixed first; the tool uses 2 because most textbook pairs miss 3.

**Error rate.**
- *Finding claims:* against the blind second coders, the primary coders found 95% of the second coders' claims, and 88% of their own claims
  were also found by them. Readers called 57% (independent) to 82% (mine) of coded claims clearly valid, and 98% or more at least arguable. The miss rate against
  a human reader is unknown.
- *Scoring:* 1% of shuffled claims are wrongly SUPPORTED. No textbook pair is wrongly NOT SUPPORTED on a region mask, but 14% are when only a
  single peak is available.

**Demo.** A fresh agent ran the skill on the three held-out papers without a failed command. It found six claims: two supported, one not specific,
two not supported and one not testable. The first version reversed the meaning of a claim about absent activity and hid stronger
rivals. Both are fixed, and the same claims were rescored, but no new agent has tested the fixed version.

## Files

`tables/independent_check.json` and `scripts/independent_check/` hold the independent check. `PREDICTION.md` holds the thresholds and the dated deviations. The thresholds were committed at 21:50 UTC on 2026-12-25 (commit 5accd98), before
the scored results were written at 22:14. The deviations were added to the file at 22:17, so their timing rests on our word. `scripts/` is numbered in run order; `05_score.py`
takes several minutes on a busy machine. `tables/` holds aggregates only. Claim-level data, quotes and
paper identities stay in `work/`, which is not committed, so that no paper is singled out. Reproducing the coding needs an LLM and will not
give identical claims.
