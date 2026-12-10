# Synthesizer intro video: where everything on screen comes from

`synthesizer_intro.mp4` is a draft. The narration and timings are in `SCRIPT.md`.

Rebuild, from the repository root:

```bash
python3 reports/synthesizer_video/prepare_assets.py              # logos, docs screenshots, benchmark points
.venv-cbma/bin/python reports/synthesizer_video/render_brains.py  # Synthesizer's maps and their scores
python3 reports/synthesizer_video/capture_sites.py               # Compose and neurosynth.org (headless Chrome)
python3 reports/synthesizer_video/narration.py                   # voice (ElevenLabs key in ~/.keys/11labs.key)
python3 reports/synthesizer_video/make_video.py                  # video + narration
```

## Look

Colours, type and logo are Neurosynth Compose's: `#0077b6`, `#023e8a` and `#ef8a24` from the
frontend's theme (`neurostore/compose/neurosynth-frontend/src/index.tsx`), Roboto, and the navbar
logo `public/static/synth.png`. That logo exists only at 113 px, so it is enlarged about 2x; a
vector original would be sharper. The Neurosynth mark is `src/assets/images/logo.png`; the
Synthesizer mark is the plugin icon (`.claude-plugin/icon.png` in the Synthesizer repository).

## Numbers and examples

| Scene | On screen | Source |
|---|---|---|
| Problem: by hand | 1,000+ hours; 1 year+ | Allen & Olkin, JAMA 1999 (mean 1,139 hours); Borah et al., BMJ Open 2017 (mean 67.3 weeks). Both are about systematic reviews in medicine, as the footer says |
| Problem: Compose | 82,000+ studies | Compose home page on 2026-12-10: 82,055 studies, 6,677,980 coordinates (`assets/site_compose_home.png`) |
| Problem: automated | “An automated meta-analysis of 247 studies” | neurosynth.org, term “emotion regulation”, captured 2026-12-10 (`assets/site_neurosynth_term.png`) |
| In your agent | Claude, Codex, Gemini, Cursor, Antigravity | the Synthesizer README's install section |
| Steps: describe, plan | the prompt, the three questions and their answers | the planning transcript in `examples/emotion-regulation/README.md` (Synthesizer repository), shortened |
| Steps: register | the criteria; “Protocol v1 registered” | the example's `review.yaml`; its `protocol/v001.json` |
| Steps: pilot | 40 abstracts, 8 study records; the review page | the example README; `docs/assets/review-page-decision.png` |
| Steps: run | 1,847 found, 628 passed abstracts, 153 included; 299 analyses, 3 maps | the example README (189 + 27 + 83 analyses); `docs/assets/results-overlay.png` |
| Why better: rules | I2, I4, E1 | full-text criteria 2 and 4 and exclusion 1 of the example's `review.yaml`, shortened |
| Why better: one paper | Li et al. 2018 (PMID 29787789): seven analyses, peak counts 11, 7, 6, 6, 2, 6, 2; one to up-regulation, one to down-regulation, five excluded with these reasons | `analyses/29787789.json` and `decisions/selection.jsonl` (protocol v2) of the example review, `~/repos/cbma-workspaces/interactive-records-er` |
| Why better: maps | Synthesizer: Dice 0.73, r 0.91. Keyword-based: Dice 0.42, r 0.52 | `assets/map_scores.json` from `render_brains.py`. The Synthesizer values match `reports/neurostore_skills/emotion_regulation_2022_records/score.json` (0.7348, 0.9055). The keyword map is the manuscript's fixed-pool baseline for this project (all analyses of all studies the search matched, run v4) |
| Why better: maps | “Morawetz et al., 2022” | the expert meta-analysis in NeuroMetaBench, named in the Synthesizer quick start |
| Evidence | 26 of 27; r² 0.56 vs 0.44 | `autonima-paper/reports/cross_project_best_baseline.csv` (paper v1.0): 27 meta-analyses in 8 reviews, against the best available search-only baseline |
| Evidence | r = 0.91 and 0.87; the other two maps 0.66 and 0.71 | the Synthesizer README's benchmark table and the emotion regulation example |
| Evidence, footer | no significant loss of accuracy in 3 of 3 agent setups | the Synthesizer README: screening F1 P ≥ 0.25, map r² P ≥ 0.16 (map r² and final recall were slightly lower in all three) |
| Get started | the two `/plugin` commands | the Synthesizer README |

## Illustrative, and said so on screen

- **The chat session** (describe, plan, register) is drawn, not recorded. It follows the emotion
  regulation example. In that review, protocol v2 followed v1 before any judgment, to narrow the
  search; the video shows only v1.
- **The terminal in the last scene** types the real install commands; the replies
  (“Marketplace added”, “Synthesizer installed”) are paraphrased.
- **The review page and results page** are real screenshots from the docs.

## Wording to check before publishing

- **“No new subscription.”** A coding-agent subscription is still needed, and larger reviews
  usually need a paid plan. The scene's footer says so.
- **“In a fraction of the time.”** No timing was measured for the example review; the claim is
  relative to the 1,000-hour figure for a manual review.
- **The rigor-against-speed chart** is a positioning sketch, not data.
- **“We tested the approach.”** The 27-meta-analysis benchmark ran AutoNIMA, the pipeline that
  Synthesizer implements as agent skills. The footer says so, and adds the agent-skills result.
- **“At up to 0.91.”** That is the best of four maps from two reviews; all four are on screen.
- **Free-tier ElevenLabs audio** needs attribution and is for non-commercial use.
