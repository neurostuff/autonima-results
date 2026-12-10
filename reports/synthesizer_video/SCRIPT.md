# Synthesizer intro video: draft script

**Revision 3 (2026-12-10), not yet voiced or rendered.** `synthesizer_intro.mp4` is still the
first draft (3:28, 444 words). This script is 422 words in 19 beats, about 167 s of speech
(~3:10 total at a natural speaking pace).

The narration lives in `narration.py` (`LINES`); the table below matches it. Seconds are estimated
(~) for the rewritten lines. The “On screen” column is the plan for the remake.

## Changed in revision 3

- **Rewritten for natural spoken delivery.** Stripped AI/marketing cadence (“Meet Synthesizer…”,
  “Today, we’re introducing…”, “state-of-the-art”, clipped fragments, and rhetorical colon punches)
  in favor of a relaxed, slightly academic voice meant to be read aloud by a researcher.
- **Tighter alignment with on-screen details.** `plan` now matches the three on-screen questions
  (where to search, which populations to include, which meta-analyses to run), and `cta` notes that
  Synthesizer is free and open source (matching the card on screen).
- **Retains revision 2’s structural cuts** (`users` removed; problem scenes and `judges` concise;
  original Neurosynth keeps the two downsides answered later in `how`).

| Beat | Narration | Speech | On screen |
|---|---|---|---|
| `title` | This is Synthesizer, the newest addition to the Neurosynth family. | ~4 s | Blue Compose-style hero: logo and “synthesizer” wordmark, the tagline, a brain map in the white pill. The family row appears along the navy band: Neurosynth → Neurosynth Compose → Synthesizer (NEW). |
| `why` | No single neuroimaging study tells the whole story. Meta-analysis combines findings across hundreds of papers to see what actually holds up. | ~8 s | A grid of 20 small studies, each a few scattered peaks. An arrow to one consensus brain map; the noise fades, the consistent peaks stay. |
| `manual` | The catch is that doing one by hand is slow, often taking over a thousand hours. | ~6 s | Four steps (Search, Screen, Extract, Analyse), then one big number: 1,000+ hours. |
| `compose` | We built Neurosynth Compose to make manual reviews much more manageable, though running one carefully is still a big commitment. | ~8 s | Compose logo and the live Compose home page in a browser frame. Then a card: “Still a major commitment”. |
| `auto` | At the other extreme, the original Neurosynth gives you an automated map in seconds, but it matches papers by keyword and pools every result they report. | ~10 s | The neurosynth.org page for “emotion regulation” (an automated meta-analysis of 247 studies). One plus (a map in seconds), then two minuses: matches papers by keyword, pools every result. |
| `intro` | To bridge that gap, we're introducing Synthesizer, an agentic workflow for systematic neuroimaging meta-analysis. | ~6 s | Blue: “Introducing Synthesizer”. A rigor-against-speed chart: Compose (rigorous, slow), Neurosynth (instant, blunt), and Synthesizer arriving in the empty corner. |
| `agent` | It uses AI agents to screen the literature right inside the coding agent you already use, like Claude, Codex, Gemini, and others. You don't need separate API keys or a new subscription. | ~13 s | Chips for Claude, Codex, Gemini, Cursor, Antigravity. Three cards: agents do the reading, no API keys, no new subscription. |
| `chat` | Getting started is straightforward: you just describe your meta-analysis in plain language. | ~5 s | Step rail (Describe, Plan, Register, Pilot, Run). A chat window: “I want to run a meta-analysis on emotion regulation” is typed and sent. |
| `plan` | The agent plans the review with you, working out where to search, which populations to include, and which meta-analyses to run. | ~8 s | The agent's three questions appear as they are named, each with the answer chosen in the example review. |
| `protocol` | Your answers become explicit, numbered criteria. Once you confirm them, they're locked in as a registered protocol before a single paper is judged. | ~9 s | The numbered criteria; “Looks good. Register it.”; a green lock: Protocol v1 registered. |
| `pilot` | Next, it runs a pilot on a small sample. A review page shows each decision alongside its evidence, so you can agree or disagree and refine the rules. | ~11 s | The real review page (screenshot). The evidence quotes are ringed, then the Agree / Disagree buttons are enlarged. |
| `judges` | Under the hood, the judges are separate, isolated agents working strictly from the registered protocol. Any rule change is logged as a formal amendment, keeping the review transparent, traceable, and reproducible. | ~12 s | Diagram: You ⇄ Orchestrator → Protocol v1 → six isolated judges → Ledger. Then the amendment line, v1 to v2, and three words: Transparent, Traceable, Reproducible. |
| `run` | Once the protocol is finalized, you run the full review. Synthesizer screens the papers, selects the analyses, and builds your maps in a fraction of the time. | ~11 s | Rail on step 5. The example's funnel (1,847 found → 628 → 153 included; 299 analyses, 3 maps), then the real results page. |
| `how` | There are two main reasons this works better than earlier automated tools. First, it applies your own criteria, like a manual review. And second, it selects individual analyses instead of pooling everything. | ~13 s | Two cards: 1 Your own criteria (three example rules), 2 Individual analyses (7 boxes, 2 selected). |
| `example` | Take this emotion regulation study, for example. It reports seven analyses. Synthesizer routes one to the up-regulation map, one to down-regulation, and excludes the other five, recording a reason for each. | ~12 s | Li et al. 2018's seven analyses. One goes to the up-regulation map, one to down-regulation, five get a red “Excluded: reason”. Last: “A keyword-based synthesis pools all seven into a single map.” |
| `maps` | The result is a map that closely matches the expert meta-analysis, while a keyword-based approach ends up much further off. | ~8 s | Three columns of brain maps: Synthesizer (Dice 0.73, r 0.91), Expert meta-analysis, Keyword-based (Dice 0.42, r 0.52). |
| `validation` | We validated the approach on Neuro-Meta-Bench, a benchmark of published expert meta-analyses. In twenty-six out of twenty-seven cases, it came closer to the expert map than search-only automation. | ~11 s | Scatter of the 27 benchmark meta-analyses; “26 of 27”; r² 0.56 vs 0.44. The card with Synthesizer's own r values goes. |
| `cta` | It's free and open source. To try it out, just add the Synthesizer plugin to your coding agent and describe your first review. | ~9 s | Blue: “Try it today.” A terminal types the two install commands and a first prompt. Plugin icon and the docs URL. |
| `outro` | That's Synthesizer, part of the Neurosynth family. | ~3 s | Logo, wordmark, “Part of the Neurosynth family”, the docs URL, and the family row. |

## Voice

ElevenLabs, voice Bella (`hpp4J3VqNfWAUOO0d1Us`), model `eleven_multilingual_v2`, speed 1.05: the
voice chosen for the AutoNIMA explainer. Free-tier audio needs attribution to ElevenLabs and is
for non-commercial use; check the terms before publishing, or replace it with your own reading.
The first draft used 2,732 of the month's 10,000 free characters; re-voicing all 19 lines in
revision 3 would use 2,658 characters (or zero if recorded with `--own`).

Written for the voice, not the page: “Neuro-Meta-Bench” and “twenty-six out of twenty-seven” are
spelled the way they should be said.

## Changing the script

1. Edit `LINES` in `narration.py`. Keep one beat per key; add or drop beats in `PLAN` in
   `make_video.py`.
2. Things come on screen when they are named: `make_video.py` looks up phrases of each line
   (for example `c("manual", "over a thousand")`). If you reword a line, a phrase it looks for may be
   gone; the render then stops and names the phrase, and that cue needs pointing at the new wording.
3. Revision 3 has not been through this yet: the cues in `make_video.py` (and the removed `users`
   beat in `PLAN`) still follow the first draft and need re-pointing at the remake.
4. `python3 narration.py` re-voices only the lines that changed, then `python3 make_video.py`.

## Reading it yourself

Record one WAV per beat into `audio/`, named `<beat>.wav` (`title.wav`, `why.wav`, …), then:

```bash
python3 narration.py --own
python3 make_video.py
```

Every scene stretches to your reading. Without ElevenLabs' character timings, on-screen events
are spread evenly across each line, so some will land a little early or late; they can be
aligned to your recording afterwards. One continuous take also works, but then it has to be
split or aligned first.
