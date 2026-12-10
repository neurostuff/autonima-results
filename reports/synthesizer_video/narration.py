"""Voiceover clips for the Synthesizer intro video, one per narration beat.

    python3 reports/synthesizer_video/narration.py                 # voice every line (ElevenLabs)
    python3 reports/synthesizer_video/narration.py --dry           # count characters, voice nothing
    python3 reports/synthesizer_video/narration.py --markdown      # print the script as a table

ElevenLabs reads its key from ~/.keys/11labs.key. Each clip is voiced with its neighbours as
context (previous_text / next_text), so the delivery carries across clips as in one take. The
with-timestamps endpoint also returns when each character is spoken; make_video.py uses that to
bring things on screen as they are named. Clips are cached under audio/ by a hash of voice,
settings and text (not the context), so editing one line re-voices only that line.

Writes audio/clips.json: key -> file, seconds, text, starts (seconds at which each character of
the text is spoken, after trimming); "_meta" -> provider, voice.

To narrate it yourself instead: record one WAV per key into audio/ (mono, any rate), then run
with --own. Durations are measured from your files; on-screen timing then falls back to an even
spread across each line, because there are no character timings.
"""

import argparse
import array
import base64
import hashlib
import json
import math
import re
import subprocess
import sys
import urllib.error
import urllib.request
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUDIO = HERE / "audio"

ELEVEN_MODEL = "eleven_multilingual_v2"
ELEVEN_SETTINGS = {"stability": 0.5, "similarity_boost": 0.75, "style": 0.1, "use_speaker_boost": True,
                   "speed": 1.05}
VOICES = {
    "Bella": "hpp4J3VqNfWAUOO0d1Us",      # professional, bright, warm; American (the voice chosen 2026-11-06)
    "Matilda": "XrExE9yKIg1WjnnlVkGX",
    "Eric": "cjVigY5qzO86Huf0OWal",
    # Voice Library voices: the API serves them on paid plans only.
    "SarahLibrary": "Nhs7eitvQWFTQBsf0yiT",
}
VOICE = "Bella"

# Written for the ear: short sentences, one idea each. Keys are the beats make_video.py times its
# scenes to, in order. Numbers are spelled the way they should be said.
LINES = {
    "title": "This is Synthesizer, the newest addition to the Neurosynth family.",
    "why": ("No single neuroimaging study tells the whole story. Meta-analysis combines findings across "
            "hundreds of papers to see what actually holds up."),
    "manual": "The catch is that doing one by hand is slow, often taking over a thousand hours.",
    "compose": ("We built Neurosynth Compose to make manual reviews much more manageable, though running "
                "one carefully is still a big commitment."),
    "auto": ("At the other extreme, the original Neurosynth gives you an automated map in seconds, but it "
             "matches papers by keyword and pools every result they report."),
    "intro": ("To bridge that gap, we're introducing Synthesizer, an agentic workflow for systematic "
              "neuroimaging meta-analysis."),
    "agent": ("It uses AI agents to screen the literature right inside the coding agent you already use, "
              "like Claude, Codex, Gemini, and others. You don't need separate API keys or a new "
              "subscription."),
    "chat": "Getting started is straightforward: you just describe your meta-analysis in plain language.",
    "plan": ("The agent plans the review with you, working out where to search, which populations to "
             "include, and which meta-analyses to run."),
    "protocol": ("Your answers become explicit, numbered criteria. Once you confirm them, they're locked "
                 "in as a registered protocol before a single paper is judged."),
    "pilot": ("Next, it runs a pilot on a small sample. A review page shows each decision alongside its "
              "evidence, so you can agree or disagree and refine the rules."),
    "judges": ("Under the hood, the judges are separate, isolated agents working strictly from the "
               "registered protocol. Any rule change is logged as a formal amendment, keeping the review "
               "transparent, traceable, and reproducible."),
    "run": ("Once the protocol is finalized, you run the full review. Synthesizer screens the papers, "
            "selects the analyses, and builds your maps in a fraction of the time."),
    "how": ("There are two main reasons this works better than earlier automated tools. First, it applies "
            "your own criteria, like a manual review. And second, it selects individual analyses instead "
            "of pooling everything."),
    "example": ("Take this emotion regulation study, for example. It reports seven analyses. Synthesizer "
                "routes one to the up-regulation map, one to down-regulation, and excludes the other five, "
                "recording a reason for each."),
    "maps": ("The result is a map that closely matches the expert meta-analysis, while a keyword-based "
             "approach ends up much further off."),
    "validation": ("We validated the approach on Neuro-Meta-Bench, a benchmark of published expert "
                   "meta-analyses. In twenty-six out of twenty-seven cases, it came closer to the expert "
                   "map than search-only automation."),
    "cta": ("It's free and open source. To try it out, just add the Synthesizer plugin to your coding "
            "agent and describe your first review."),
    "outro": "That's Synthesizer, part of the Neurosynth family.",
}


def seconds(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                          "default=nw=1:nk=1", str(path)], capture_output=True, text=True, check=True)
    return float(out.stdout)


def post(url, body, headers):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST", headers={
        "Content-Type": "application/json", "User-Agent": "synthesizer-explainer/1.0", **headers})
    with urllib.request.urlopen(req, timeout=180) as resp:
        return resp.read()


def eleven(text, voice, previous=None, following=None):
    """Returns (mp3 bytes, per-character start times or None)."""
    key = Path.home().joinpath(".keys", "11labs.key").read_text().strip()
    body = {"text": text, "model_id": ELEVEN_MODEL, "voice_settings": ELEVEN_SETTINGS}
    if previous:
        body["previous_text"] = previous
    if following:
        body["next_text"] = following
    base = f"https://api.elevenlabs.io/v1/text-to-speech/{VOICES[voice]}"
    out = json.loads(post(f"{base}/with-timestamps?output_format=mp3_44100_128", body, {"xi-api-key": key}))
    align = out.get("alignment") or {}
    starts = align.get("character_start_times_seconds")
    if not starts or "".join(align.get("characters", [])) != text:
        starts = None
    return base64.b64decode(out["audio_base64"]), starts


def save(data: bytes, path: Path) -> float:
    """Decode to WAV, then trim to the speech. Returns the seconds trimmed from the start."""
    raw = path.with_suffix(".raw")
    raw.write_bytes(data)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-ac", "1", "-ar", "44100", str(path)],
                   check=True)
    raw.unlink()
    return clean(path)


def clean(path: Path, floor_db=-45.0, min_speech=0.06, lead=0.05, tail=0.12, fade_in=0.01, fade_out=0.04):
    """Cut a clip to its sustained speech, with a little room either side and short fades.

    ElevenLabs files sometimes end with a loud burst of a few tens of milliseconds after the
    speech has decayed; it played as a blip between lines. Speech is any run above floor_db
    lasting min_speech or longer, so an isolated burst at either end is dropped.
    Returns the seconds removed from the start."""
    with wave.open(str(path)) as fh:
        rate, frames = fh.getframerate(), fh.readframes(fh.getnframes())
    x = array.array("h", frames)
    hop = int(rate * 0.01)
    loud = [20 * math.log10(max(1e-9, math.sqrt(sum(v * v for v in x[i:i + hop]) / hop) / 32768)) > floor_db
            for i in range(0, len(x) - hop, hop)]
    need, runs, start = int(min_speech / 0.01), [], None
    for i, on in enumerate(loud + [False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            if i - start >= need:
                runs.append((start, i))
            start = None
    if not runs:
        return 0.0
    a = max(0, runs[0][0] * hop - int(lead * rate))
    b = min(len(x), runs[-1][1] * hop + int(tail * rate))
    y = x[a:b]
    fi, fo = int(fade_in * rate), int(fade_out * rate)
    for i in range(min(fi, len(y))):
        y[i] = int(y[i] * i / fi)
    for i in range(min(fo, len(y))):
        y[len(y) - 1 - i] = int(y[len(y) - 1 - i] * i / fo)
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(rate)
        fh.writeframes(y.tobytes())
    return a / rate


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voice", choices=list(VOICES), default=VOICE)
    ap.add_argument("--dry", action="store_true", help="count characters and exit")
    ap.add_argument("--markdown", action="store_true", help="print the script as a Markdown table")
    ap.add_argument("--own", action="store_true",
                    help="use your own recordings: audio/<key>.wav for every key, no ElevenLabs")
    args = ap.parse_args()
    keys = list(LINES)
    chars = sum(len(t) for t in LINES.values())
    words = sum(len(t.split()) for t in LINES.values())
    if args.markdown:
        print("| Beat | Narration |\n|---|---|")
        for k in keys:
            print(f"| `{k}` | {LINES[k]} |")
        return 0
    if args.dry:
        print(f"{len(keys)} lines, {words} words, {chars} characters")
        return 0
    AUDIO.mkdir(exist_ok=True)
    clips = {}
    if args.own:
        for key in keys:
            src = AUDIO / f"{key}.wav"
            if not src.exists():
                sys.exit(f"missing {src}")
            path = AUDIO / f"{key}_own.wav"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-ac", "1", "-ar", "44100", str(path)],
                           check=True)
            clean(path)
            clips[key] = {"file": path.name, "seconds": round(seconds(path), 3), "text": LINES[key], "starts": None}
        clips["_meta"] = {"provider": "own", "voice": "own"}
    else:
        tag = f"elevenlabs|{ELEVEN_MODEL}|{args.voice}|{json.dumps(ELEVEN_SETTINGS, sort_keys=True)}"
        old = json.loads((AUDIO / "clips.json").read_text()) if (AUDIO / "clips.json").exists() else {}
        for i, key in enumerate(keys):
            text = LINES[key]
            digest = hashlib.sha256(f"{tag}|{text}".encode()).hexdigest()[:12]
            path = AUDIO / f"{key}_{digest}.wav"
            starts = (old.get(key) or {}).get("starts") if (old.get(key) or {}).get("file") == path.name else None
            if not path.exists():
                try:
                    data, raw = eleven(text, args.voice, LINES[keys[i - 1]] if i else None,
                                       LINES[keys[i + 1]] if i + 1 < len(keys) else None)
                except urllib.error.HTTPError as err:
                    sys.exit(f"ElevenLabs refused {key}: HTTP {err.code} {err.read()[:300]!r}")
                cut = save(data, path)
                starts = [round(max(0.0, s - cut), 3) for s in raw] if raw else None
                print(f"voiced {key}", file=sys.stderr)
            clips[key] = {"file": path.name, "seconds": round(seconds(path), 3), "text": text, "starts": starts}
        # Drop superseded voiced clips only (<key>_<hash>.wav); never a recording of your own.
        for stale in AUDIO.glob("*.wav"):
            if re.fullmatch(r"[a-z]+_[0-9a-f]{12}\.wav", stale.name) and \
                    stale.name not in {c["file"] for c in clips.values()}:
                stale.unlink()
        clips["_meta"] = {"provider": "elevenlabs", "voice": args.voice}
    (AUDIO / "clips.json").write_text(json.dumps(clips, indent=1))
    total = sum(c["seconds"] for k, c in clips.items() if k != "_meta")
    print(json.dumps({k: c["seconds"] for k, c in clips.items() if k != "_meta"}, indent=1))
    print(f"{words} words, {chars} characters, total speech {total:.1f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
