# Synthesizer intro video: draft script

**Revision 2 (2026-12-10), not yet voiced or rendered.** `synthesizer_intro.mp4` is still the
first draft (3:28, 444 words). This script is 368 words in 19 beats, about 149 s of speech,
so the remake should run close to 3:00.

The narration lives in `narration.py` (`LINES`); the table below matches it. Seconds are measured
from the current voicing for unchanged lines and estimated (~) for rewritten ones. The “On screen”
column is the plan for the remake.

## Changed in revision 2

- **`users` removed.** The line about reviews “planned from scratch by new users” is gone, and
  the card with those r values leaves the evidence scene.
- **Problem scenes shortened** (`why`, `manual`, `compose`, `auto`): 119 words to 73. Each is now
  one or two sentences. The original Neurosynth keeps two downsides, keyword matching and pooling,
  because the “why it's better” section answers exactly those two.
- **`judges` shortened**: 37 words to 29, same three points (isolated, protocol only, recorded
  amendments).

| Beat | Narration | Speech | On screen |
|---|---|---|---|
| `title` | Meet Synthesizer. The newest member of the Neurosynth family. | 3 s | Blue Compose-style hero: logo and “synthesizer” wordmark, the tagline, a brain map in the white pill. The family row appears along the navy band: Neurosynth → Neurosynth Compose → Synthesizer (NEW). |
| `why` | No single brain imaging study is definitive. Meta-analysis combines hundreds of them, to show what holds up. | ~7 s | A grid of 20 small studies, each a few scattered peaks. An arrow to one consensus brain map; the noise fades, the consistent peaks stay. |
| `manual` | But doing one by hand is slow. It can take more than a thousand hours. | ~5 s | Four steps (Search, Screen, Extract, Analyse), then one big number: 1,000+ hours. |
| `compose` | We built Neurosynth Compose to streamline that work. But a careful review is still a major commitment. | ~7 s | Compose logo and the live Compose home page in a browser frame. Then a card: “Still a major commitment”. |
| `auto` | The original Neurosynth takes the opposite approach: an automated map, in seconds. But it matches papers by keyword, and pools every result they report. | ~10 s | The neurosynth.org page for “emotion regulation” (an automated meta-analysis of 247 studies). One plus (a map in seconds), then two minuses: matches papers by keyword, pools every result. |
| `intro` | Today, we're introducing Synthesizer: agentic, systematic meta-analysis for neuroimaging. | 6 s | Blue: “Introducing Synthesizer”. A rigor-against-speed chart: Compose (rigorous, slow), Neurosynth (instant, blunt), and Synthesizer arriving in the empty corner. |
| `agent` | It uses state-of-the-art AI agents to review the papers for you. And it runs in the coding agent you already use: Claude, Codex, Gemini, and others. No API keys. No new subscription. | 13 s | Chips for Claude, Codex, Gemini, Cursor, Antigravity. Three cards: agents do the reading, no API keys, no new subscription. |
| `chat` | Getting started is easy. Just describe your meta-analysis, in plain language. | 4 s | Step rail (Describe, Plan, Register, Pilot, Run). A chat window: “I want to run a meta-analysis on emotion regulation” is typed and sent. |
| `plan` | The agent plans the review with you: where to search, who to include, and which maps to make. | 5 s | The agent's three questions appear as they are named, each with the answer chosen in the example review. |
| `protocol` | Your answers become numbered criteria. Once you confirm them, they're registered as the protocol, before any paper is judged. | 8 s | The numbered criteria; “Looks good. Register it.”; a green lock: Protocol v1 registered. |
| `pilot` | Next comes a pilot, on a small sample. A review page shows every decision beside its evidence. You agree or disagree, then refine the rules. | 10 s | The real review page (screenshot). The evidence quotes are ringed, then the Agree / Disagree buttons are enlarged. |
| `judges` | The judges are separate, isolated agents, working only from the registered protocol. Any change to the rules is a recorded amendment, so your review stays transparent, traceable, and reproducible. | ~13 s | Diagram: You ⇄ Orchestrator → Protocol v1 → six isolated judges → Ledger. Then the amendment line, v1 to v2, and three words: Transparent, Traceable, Reproducible. |
| `run` | When the rules are final, run the full review. Synthesizer screens the literature, selects the analyses, and builds your maps, in a fraction of the time. | 9 s | Rail on step 5. The example's funnel (1,847 found → 628 → 153 included; 299 analyses, 3 maps), then the real results page. |
| `how` | Why does this beat earlier automated tools? Two reasons. It applies your own criteria, like a manual review. And it selects individual analyses, instead of pooling everything. | 12 s | Two cards: 1 Your own criteria (three example rules), 2 Individual analyses (7 boxes, 2 selected). |
| `example` | Take this emotion regulation study. It reports seven analyses. Synthesizer sends one to the up-regulation map, one to down-regulation, and excludes the other five, each with a reason. | 12 s | Li et al. 2018's seven analyses. One goes to the up-regulation map, one to down-regulation, five get a red “Excluded: reason”. Last: “A keyword-based synthesis pools all seven into a single map.” |
| `maps` | The result: a map that closely matches the experts'. The keyword-based map is much further off. | 7 s | Three columns of brain maps: Synthesizer (Dice 0.73, r 0.91), Expert meta-analysis, Keyword-based (Dice 0.42, r 0.52). |
| `validation` | We tested the approach on Neuro-Meta-Bench, a benchmark of expert meta-analyses. In twenty-six of twenty-seven, it came closer to the experts' map than search-only automation. | 11 s | Scatter of the 27 benchmark meta-analyses; “26 of 27”; r² 0.56 vs 0.44. The card with Synthesizer's own r values goes. |
| `cta` | Try it today. Add the Synthesizer plugin to your agent, and describe your first review. | 5 s | Blue: “Try it today.” A terminal types the two install commands and a first prompt. Plugin icon and the docs URL. |
| `outro` | Synthesizer. Part of the Neurosynth family. | 3 s | Logo, wordmark, “Part of the Neurosynth family”, the docs URL, and the family row. |

## Voice

ElevenLabs, voice Bella (`hpp4J3VqNfWAUOO0d1Us`), model `eleven_multilingual_v2`, speed 1.05: the
voice chosen for the AutoNIMA explainer. Free-tier audio needs attribution to ElevenLabs and is
for non-commercial use; check the terms before publishing, or replace it with your own reading.
The first draft used 2,732 of the month's 10,000 free characters; re-voicing the five
rewritten lines would use about 600 more.

Written for the voice, not the page: “Neuro-Meta-Bench” and “twenty-six of twenty-seven” are
spelled the way they should be said.

## Changing the script

1. Edit `LINES` in `narration.py`. Keep one beat per key; add or drop beats in `PLAN` in
   `make_video.py`.
2. Things come on screen when they are named: `make_video.py` looks up phrases of each line
   (for example `c("manual", "more than a thousand")`). If you reword a line, a phrase it looks for may be
   gone; the render then stops and names the phrase, and that cue needs pointing at the new wording.
3. Revision 2 has not been through this yet: the cues for the five rewritten lines and the
   `users` beat in `PLAN` still follow the first draft, and are re-pointed at the remake.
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
