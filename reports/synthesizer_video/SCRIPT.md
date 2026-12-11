# Synthesizer intro video: draft script

**Revision 4 (2026-12-10), voiced and rendered.** `synthesizer_intro.mp4` is 2:25: 9 scenes,
13 beats, 290 words, 128 s of speech, with the revised Synthesizer logo and the deep-navy /
cool-slate visual system.

The narration lives in `narration.py` (`LINES`); the table below matches it. Seconds in the table
are the estimates made before voicing; `python3 make_video.py --schedule` prints the real times.
The “On screen” column matches `make_video.py`.

## Changed in revision 4

- **Tightened to ~2 minutes (16 scenes → 9 scenes, 422 words → 294 words):**
  - Dropped standalone `why` and `manual` scenes; folded the 1,000+ hours manual cost into `compose`.
  - Cut the `judges` architecture slide so steps 1–5 (`chat → plan → protocol → pilot → run`) run
    continuously on one uninterrupted walkthrough rail.
  - Merged `how` into `example` (avoiding explaining pooling twice) and removed “recording a reason
    for each”.
  - Merged `validation` into `maps` (single emotion-regulation result + NeuroMetaBench `26 of 27`
    headline callout bar).
  - Merged `outro` into `cta` so the video ends cleanly on **“Try it now.”** with the Neurosynth
    family strip in the bottom band.
- **Sharper explanations:**
  - `auto` spells out the concrete downsides of keyword search (irrelevant papers) and pooling
    (mixing unrelated contrasts).
  - `pilot` highlights the ~40-study pilot and its purpose (assessing criteria and amending the
    protocol as needed).
  - `run` introduces within-paper results as “reported contrasts or analyses” on first mention.
- **Updated branding & embed contrast:**
  - Replaced the generic plugin icon with the revised Neurosynth-family circular Synthesizer mark
    (layered brain + coordinate grid on deep navy); retired the old circuit-brain icon.
  - Deep midnight-navy bookends (`title`, `intro`, `cta`) + cool-slate minimal-chrome content slides
    with Source Serif 4 and IBM Plex Sans typography.

| Beat | Narration | Speech | On screen |
|---|---|---|---|
| `title` | This is Synthesizer, the newest addition to the Neurosynth family. | ~4 s | Deep-navy hero: new Synthesizer mark and serif/sans wordmark, tagline, brain map in a subtle glowing slate pill. Bottom band: “PART OF THE NEUROSYNTH FAMILY” pairing Neurosynth Compose (manual) and Synthesizer (agentic). |
| `compose` | Rigorous neuroimaging meta-analysis by hand can take over a thousand hours. We built Neurosynth Compose to help, but screening hundreds of papers yourself is still a big commitment. | ~11 s | Cool-slate slide: `1,000+ hours` stat badge, Neurosynth Compose header + live home page in a browser frame, and “Still a big commitment” callout card. |
| `auto` | At the other extreme, the original Neurosynth gives you a map in seconds. The tradeoff is noise: keyword matching pulls in irrelevant papers, and pooling every result mixes unrelated contrasts together. | ~13 s | The `neurosynth.org` page for “emotion regulation”, clean “Neurosynth” wordmark (no circuit-brain icon), one green plus (a map in seconds), and two clear red downside cards. |
| `intro` | To bridge that gap, we built Synthesizer, an agentic workflow for systematic neuroimaging meta-analysis. | ~6 s | Deep-navy pivot: “Introducing Synthesizer” beside the rigor-against-speed chart (Compose, Neurosynth, and Synthesizer arriving in the top-right corner). |
| `agent` | AI agents handle the screening right inside the coding agent you already use, like Claude, Codex, Gemini, and others, with no API keys or new subscription. | ~10 s | Chips for Claude, Codex, Gemini, Cursor, Antigravity + three crisp cards (AI agents screen the literature, no API keys, no new subscription). |
| `chat` | To start, just describe your meta-analysis in plain language. | ~4 s | Continuous 5-step rail on step 1 (**Describe**). Chat window types and sends “I want to run a meta-analysis on emotion regulation”. |
| `plan` | The agent plans the review with you: where to search, which populations to include, and which meta-analyses to run. | ~7 s | Step 2 (**Plan**). The three planning questions appear with the example answers. |
| `protocol` | Those choices become numbered criteria, locked into a registered protocol before any paper is screened. | ~6 s | Step 3 (**Register**). Numbered criteria; “Looks good. Register it.”; green lock: Protocol v1 registered. |
| `pilot` | Next, Synthesizer runs a quick pilot on around forty studies. A review page shows each decision beside its evidence, letting you assess the criteria and amend the protocol as needed. | ~12 s | Step 4 (**Pilot**). Prominent **`Pilot: ~40 studies`** badge (40 abstracts · 8 study records), real review page screenshot, evidence highlight, Agree / Disagree zoom, and versioned-amendment note. |
| `run` | Once the protocol looks good, Synthesizer runs the full review: screening papers, selecting the reported contrasts or analyses that match, and building your maps. | ~10 s | Step 5 (**Run**) on the same rail. Example funnel (1,847 found → 628 → 153 included; 299 analyses, 3 maps) transitioning to the real results page. |
| `example` | Unlike earlier automated tools, Synthesizer applies your criteria and judges individual analyses. Out of seven in this emotion regulation study, it sends one to up-regulation, one to down-regulation, and excludes the other five. | ~13 s | Li et al. 2018's seven analyses with a compact custom-criteria badge. One routes to up-regulation, one to down-regulation, five are excluded. Bottom callout: keyword synthesis pools all seven into one map. |
| `maps` | The result closely matches the expert map, while a keyword-based synthesis is much further off. Across Neuro-Meta-Bench, this workflow beat search-only automation on twenty-six out of twenty-seven expert meta-analyses. | ~12 s | Three brain-map columns: Synthesizer (Dice 0.73, r 0.91), Expert meta-analysis (Morawetz et al., 2022), Keyword-based (Dice 0.42, r 0.52), plus a bottom NeuroMetaBench banner (“26 of 27 meta-analyses closer to experts · mean r² 0.56 vs. 0.44”). |
| `cta` | Try it now. Synthesizer is free and open source; just add the plugin to your coding agent and describe your first review. | ~9 s | Deep-navy finale: **“Try it now.”**, Claude Code terminal typing the two install commands and first prompt, new Synthesizer mark, URL pill, and the Neurosynth family strip in the bottom band. |

## Voice

ElevenLabs, voice Sarah (`EXAVITQu4vr4xnSDxMaL`), model `eleven_v4`, speed 1.05, chosen on
2026-12-10 from samples; the earlier drafts used Bella on `eleven_multilingual_v2`. Free-tier audio
needs attribution to ElevenLabs and is for non-commercial use; check the terms before publishing,
or replace it with your own reading. One full voicing of this script is 1,898 characters.

Written for the voice, not the page: “Neuro-Meta-Bench” and “twenty-six out of twenty-seven” are
spelled the way they should be said.

## Changing the script

1. Edit `LINES` in `narration.py`. Keep one beat per key; add or drop beats in `PLAN` in
   `make_video.py`.
2. Things come on screen when they are named: `make_video.py` looks up phrases of each line
   (for example `c("compose", "over a thousand hours")`). If you reword a line, a phrase it looks for
   may be gone; the render then stops and names the phrase, and that cue needs pointing at the new
   wording.
3. `python3 narration.py` re-voices only the lines that changed, then `python3 make_video.py`.

## Reading it yourself

Record one WAV per beat into `audio/`, named `<beat>.wav` (`title.wav`, `compose.wav`, …), then:

```bash
python3 narration.py --own
python3 make_video.py
```

Every scene stretches to your reading. Without ElevenLabs' character timings, on-screen events
are spread evenly across each line, so some will land a little early or late; they can be
aligned to your recording afterwards. One continuous take also works, but then it has to be
split or aligned first.
