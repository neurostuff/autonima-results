"""Synthesizer intro video (1080p, 30 fps, ~2 min, 9 scenes).

    python3 reports/synthesizer_video/make_video.py                    # renders synthesizer_intro.mp4
    python3 reports/synthesizer_video/make_video.py --still 52.0       # one frame, by time
    python3 reports/synthesizer_video/make_video.py --at example:end   # one frame, at end of a scene
    python3 reports/synthesizer_video/make_video.py --schedule         # scene and narration times

Scenes are timed to the narration (narration.py writes audio/clips.json with each line's length
and character timings). When clips are absent or outdated, lengths are estimated from LINES so
stills and schedules always work without spending TTS quota.
"""

import argparse
import csv
import json
import math
import subprocess
import sys
import wave
from multiprocessing import Pool
from pathlib import Path

import cairo

from kit import (ASSETS, AUDIO, BLUE, BLUE_L, CERULEAN, CLIPS, DARK_BAND, DARK_TOP, DIM, FONT_BOLD,
                 FONT_MED, FONT_MONO, FONT_SANS, FONT_SERIF, FPS, GREEN, GREY, H, HERE, INK, LINE,
                 MUTED, NAVY, ORANGE, ORANGE_L, PAPER, RED, SURFACE, TINT, W, WHITE, _active_clip,
                 arrow, brain, browser, card, check, clamp, cross, dark_page, ease, esc, fall,
                 heading, hrule, lerp, light_page, lock, mix, paste, rgb, rgba, rise, rrect,
                 said, shadow, speech, synth_icon, text, text_size, tight, vrule, wordmark)

ST = {}                          # narration key -> seconds into its scene at which the line starts
_PROGRESS = 0.0                  # updated per rendered frame for the bottom progress bar


def c(key, phrase=None, shift=0.0):
    """Seconds into the scene at which `phrase` of line `key` is spoken (or the line starts)."""
    return ST[key] + (said(key, phrase) if phrase else 0.0) + shift


def typed(s, t, t0, cps=28):
    return s[:int(clamp((t - t0) * cps, 0, len(s)))]


def caret(t):
    return "▍" if (t * 2) % 2 < 1.2 else " "


# --------------------------------------------------------------------------- #
# Brand marks & Option-1 Neurosynth family strip
# --------------------------------------------------------------------------- #

def family_icon(ctx, which, cx, cy, size, a=1.0, ring=None):
    """Draw Compose (master Neurosynth layered brain) or Synthesizer (Concept A) centred on (cx, cy)."""
    if a <= 0:
        return
    if which == "synthesizer":
        synth_icon(ctx, cx, cy, size, a, ring=ring)
        return
    x, y = cx - size / 2, cy - size / 2
    paste(ctx, "logo_compose.png", x, y, size, a)
    if ring:
        rgba(ctx, ring, a)
        ctx.set_line_width(max(1.8, size * 0.024))
        ctx.arc(cx, cy, size / 2 - 0.5, 0, 2 * math.pi)
        ctx.stroke()


def family_band(ctx, cy, a_hdr, a_comp, a_syn, size=66):
    """Clean sentence-case Option-1 family strip in the dark bottom band:
    Neurosynth family  |  Neurosynth Compose (Manual)   ·   Synthesizer (Agentic)
    """
    hdr_lbl = "Neurosynth family"
    hw, hh = text_size(ctx, hdr_lbl, 22, FONT_MED)
    w_hdr = 38 + 14 + hw

    ns, ss = 25, 19
    cw1 = text_size(ctx, "Neurosynth Compose", ns, FONT_BOLD)[0]
    cw2 = text_size(ctx, "Manual meta-analysis", ss, FONT_SANS)[0]
    w_comp = size + 18 + max(cw1, cw2)

    sw1 = text_size(ctx, "Synthesizer", ns, FONT_BOLD)[0]
    sw2 = text_size(ctx, "Agentic meta-analysis", ss, FONT_SANS)[0]
    w_syn = size + 18 + max(sw1, sw2)

    gap1, gap2 = 60, 76
    total = w_hdr + gap1 + w_comp + gap2 + w_syn
    x = (W - total) / 2

    if a_hdr > 0:
        family_icon(ctx, "compose", x + 19, cy, 38, a_hdr)
        text(ctx, hdr_lbl, x + 52, cy - hh / 2, 22, FONT_MED, WHITE, 0.78 * a_hdr)
        vrule(ctx, x + w_hdr + gap1 / 2, cy - 26, 52, WHITE, 0.20 * a_hdr, 1.5)
    x += w_hdr + gap1

    if a_comp > 0:
        family_icon(ctx, "compose", x + size / 2, cy, size, a_comp)
        tx = x + size + 18
        text(ctx, "Neurosynth Compose", tx, cy - 27, ns, FONT_BOLD, WHITE, a_comp)
        text(ctx, "Manual meta-analysis", tx, cy + 5, ss, FONT_SANS, WHITE, 0.68 * a_comp)
    x += w_comp + gap2

    if a_syn > 0:
        rgba(ctx, WHITE, 0.35 * a_syn)
        ctx.arc(x - gap2 / 2, cy, 3.5, 0, 2 * math.pi)
        ctx.fill()
        family_icon(ctx, "synthesizer", x + size / 2, cy, size, a_syn, ring=mix(BLUE_L, WHITE, 0.25))
        tx = x + size + 18
        text(ctx, "Synthesizer", tx, cy - 27, ns, FONT_BOLD, WHITE, a_syn)
        text(ctx, "Agentic meta-analysis", tx, cy + 5, ss, FONT_SANS, WHITE, 0.68 * a_syn)


# --------------------------------------------------------------------------- #
# 1. Title
# --------------------------------------------------------------------------- #

def s_title(ctx, t):
    dark_page(ctx, band=170, progress=_PROGRESS)
    p = rise(t, 0.12, 0.8)
    # Compose-inspired white half-pill on the right, clean figure-ground contrast on deep navy
    px = lerp(W + 40, 1170, p)
    rrect(ctx, px, 145, 1160, 520, 260)
    rgba(ctx, WHITE, 0.98)
    ctx.fill()
    brain(ctx, "synthesizer_down_regulation_lateral", px + 125, 185, 595, rise(t, 0.32, 0.7))

    # Left: architectural wordmark + plain subtitle + clean sentence-case family line
    q = rise(t, 0.18, 0.7)
    wordmark(ctx, 120, 224 + 14 * (1 - q), 118, q, WHITE, True, ring=mix(BLUE_L, WHITE, 0.25))
    r = rise(t, c("title", "Synthesizer", 0.2), 0.7)
    text(ctx, "Evidence synthesis for neuroimaging,\nrun by your own coding agent.", 124, 396 + 10 * (1 - r),
         42, FONT_SANS, WHITE, 0.88 * r, spacing=1.24)
    f = rise(t, c("title", "newest addition"), 0.6)
    hrule(ctx, 124, 558, 44 * f, ORANGE_L, f, 3)
    text(ctx, "Part of the Neurosynth family", 184, 544, 24, FONT_MED, WHITE, 0.75 * f)

    t_fam = c("title", "Neurosynth family", -0.35)
    family_band(ctx, H - 85, rise(t, t_fam, 0.5), rise(t, t_fam + 0.16, 0.5),
                rise(t, t_fam + 0.32, 0.5), size=66)


# --------------------------------------------------------------------------- #
# 2. Manual + Neurosynth Compose (editorial hairline column, no card cages)
# --------------------------------------------------------------------------- #

def s_compose(ctx, t):
    light_page(ctx, progress=_PROGRESS)
    heading(ctx, "Manual meta-analysis is rigorous, but slow.", t)

    lx, lw = 120, 690

    # Block 1: 1,000+ hours (pure typography, no box)
    t0 = c("compose", "over a thousand hours", -0.2)
    p = rise(t, t0, 0.5)
    hours = int(round(1000 * ease(clamp((t - t0) / 1.0))))
    text(ctx, f"{hours:,}+ hours", lx, 180 + 8 * (1 - p), 62, FONT_BOLD, CERULEAN, p)
    text(ctx, "Typical effort to search, screen, extract, and code a manual review.",
         lx, 260 + 8 * (1 - p), 24, FONT_SANS, MUTED, p, width=lw, spacing=1.25)

    # Hairline divider
    a = rise(t, c("compose", "Neurosynth Compose", -0.25), 0.55)
    hrule(ctx, lx, 356, lw, LINE, a)

    # Block 2: Neurosynth Compose
    family_icon(ctx, "compose", lx + 30, 424 + 8 * (1 - a), 60, a, ring=LINE)
    text(ctx, "Neurosynth Compose", lx + 78, 396 + 8 * (1 - a), 32, FONT_BOLD, INK, a)
    text(ctx, "Streamlined interface for manual meta-analysis", lx + 78, 438 + 8 * (1 - a), 22, FONT_SANS, MUTED, a)
    pts = [
        "82,000+ pre-extracted neuroimaging studies",
        "Curate, annotate, and analyse in your browser",
        "Free and open source",
    ]
    for i, lbl in enumerate(pts):
        k = a * rise(t, c("compose", "Neurosynth Compose") + 0.30 + i * 0.25, 0.4)
        yy = 498 + i * 44
        check(ctx, lx + 12, yy + 14, 16, GREEN, k, 3.2)
        text(ctx, lbl, lx + 38, yy, 24, FONT_SANS, INK, k)

    # Hairline divider + takeaway
    v = rise(t, c("compose", "still a big commitment", -0.35), 0.5)
    hrule(ctx, lx, 668, lw, LINE, v)
    text(ctx, "Still a big commitment", lx, 700 + 8 * (1 - v), 28, FONT_BOLD, ORANGE, v)
    text(ctx, "Screening and coding hundreds of papers yourself still takes months of dedicated work.",
         lx, 744 + 8 * (1 - v), 24, FONT_SANS, MUTED, v, width=lw, spacing=1.25)

    # Right: real Compose site (only elevated element)
    b = rise(t, c("compose", "Neurosynth Compose", -0.35), 0.7)
    browser(ctx, "site_compose_home.png", 870, 184 + 12 * (1 - b), 930, "compose.neurosynth.org", b,
            crop=(72, 0, 2736, 1630))


# --------------------------------------------------------------------------- #
# 3. Original Automated Neurosynth (hairline list, no stacked card boxes)
# --------------------------------------------------------------------------- #

AUTO_DOWNSIDES = [
    ("Keyword matching pulls in irrelevant papers",
     "No custom inclusion or exclusion criteria for tasks, methods, or populations.",
     "keyword matching"),
    ("Pooling every result mixes unrelated contrasts",
     "Up-regulation, down-regulation, connectivity, and control maps are combined into one.",
     "pooling every result"),
]


def s_auto(ctx, t):
    light_page(ctx, progress=_PROGRESS)
    heading(ctx, "Automated meta-analysis is instant, but noisy.", t)

    b = rise(t, c("auto", "original Neurosynth", -0.3), 0.7)
    browser(ctx, "site_neurosynth_term.png", 120, 184 + 12 * (1 - b), 780, "neurosynth.org", b,
            crop=(260, 116, 1760, 1400))

    x, rw = 964, 836
    text(ctx, "Neurosynth", x, 190, 36, FONT_BOLD, INK, b)
    text(ctx, "Original automated platform  ·  Yarkoni et al., 2011", x, 240, 22, FONT_SANS, MUTED, b)

    # Upside
    g = rise(t, c("auto", "a map in seconds", -0.2), 0.45)
    hrule(ctx, x, 300, rw, LINE, g)
    check(ctx, x + 14, 344 + 6 * (1 - g), 20, GREEN, g, 3.8)
    text(ctx, "A map for any term, in seconds", x + 46, 326 + 6 * (1 - g), 28, FONT_MED, INK, g)

    # Two clear downsides separated by 1 px hairlines
    for i, (title, sub, phrase) in enumerate(AUTO_DOWNSIDES):
        k = rise(t, c("auto", phrase, -0.15), 0.5)
        y = 414 + i * 184
        hrule(ctx, x, y, rw, LINE, k)
        cross(ctx, x + 14, y + 48 + 6 * (1 - k), 19, RED, k, 3.8)
        text(ctx, title, x + 46, y + 30 + 6 * (1 - k), 28, FONT_BOLD, INK, k, width=rw - 46)
        text(ctx, sub, x + 46, y + 76 + 6 * (1 - k), 23, FONT_SANS, MUTED, k, width=rw - 46, spacing=1.22)


# --------------------------------------------------------------------------- #
# 4. Pivot: Introducing Synthesizer (clean scientific quadrant figure)
# --------------------------------------------------------------------------- #

def s_intro(ctx, t):
    dark_page(ctx, progress=_PROGRESS)
    p = rise(t, c("intro", "Synthesizer", -0.25), 0.7)
    wordmark(ctx, 120, 286 + 14 * (1 - p), 114, p, WHITE, True, ring=mix(BLUE_L, WHITE, 0.25))
    q = rise(t, c("intro", "agentic"), 0.6)
    text(ctx, "An agentic workflow for systematic\nneuroimaging meta-analysis.", 124, 456 + 10 * (1 - q),
         40, FONT_SANS, WHITE, 0.88 * q, spacing=1.24)

    # Right: crisp white scientific quadrant plot (no pulsing radar rings, no grey capsule pill)
    a = rise(t, 0.2, 0.65)
    x, y, w, h = 1040, 165, 760, 720
    rrect(ctx, x, y, w, h, 16)
    rgba(ctx, WHITE, a)
    ctx.fill()
    ox, oy, ex, ey = x + 98, y + h - 98, x + w - 58, y + 66
    # Quiet dashed quadrant midpoint guides
    ctx.save()
    rgba(ctx, LINE, 0.85 * a)
    ctx.set_line_width(1.5)
    ctx.set_dash([6, 6])
    mx, my = (ox + ex) / 2, (oy + ey) / 2
    ctx.move_to(mx, ey + 10)
    ctx.line_to(mx, oy)
    ctx.move_to(ox, my)
    ctx.line_to(ex - 10, my)
    ctx.stroke()
    ctx.restore()

    arrow(ctx, ox, oy, ex, oy, MUTED, a, 2.5, 12)
    arrow(ctx, ox, oy, ox, ey, MUTED, a, 2.5, 12)
    text(ctx, "Speed", ex - 4, oy + 18, 23, FONT_MED, MUTED, a, "right")
    ctx.save()
    ctx.translate(ox - 48, ey + 6)
    ctx.rotate(-math.pi / 2)
    text(ctx, "Rigor", 0, 0, 23, FONT_MED, MUTED, a, "right")
    ctx.restore()

    # Compose (top-left)
    kc = rise(t, 0.5, 0.5)
    cx, cy = ox + 150, ey + 130
    family_icon(ctx, "compose", cx, cy, 74, kc, ring=LINE)
    text(ctx, "Neurosynth Compose", cx, cy + 48, 22, FONT_BOLD, INK, kc, "center")
    text(ctx, "Manual · rigorous, slow", cx, cy + 78, 19, FONT_SANS, MUTED, kc, "center")

    # Original Neurosynth (bottom-right: clean data point, not a pill button)
    kn = rise(t, 0.8, 0.5)
    nx, ny = ex - 150, oy - 140
    rgba(ctx, GREY, kn)
    ctx.arc(nx, ny, 11, 0, 2 * math.pi)
    ctx.fill()
    text(ctx, "Neurosynth", nx, ny + 24, 22, FONT_BOLD, INK, kn, "center")
    text(ctx, "2011 · instant, noisy", nx, ny + 54, 19, FONT_SANS, MUTED, kn, "center")

    # Synthesizer (top-right: crisp Concept A mark, clean arrival)
    s0 = c("intro", "Synthesizer")
    s = rise(t, s0, 0.65)
    sx, sy = ex - 150, ey + 130
    family_icon(ctx, "synthesizer", sx, sy, 88 * (0.8 + 0.2 * s), s)
    text(ctx, "Synthesizer", sx, sy + 56, 25, FONT_BOLD, CERULEAN, s, "center")
    text(ctx, "Agentic · rigorous, at scale", sx, sy + 88, 19, FONT_SANS, MUTED, s, "center")


# --------------------------------------------------------------------------- #
# 5. Runs inside your coding agent (editorial columns, no 3-card SaaS grid)
# --------------------------------------------------------------------------- #

AGENTS = [("Claude", "Claude"), ("Codex", "Codex"), ("Gemini", "Gemini"),
          ("Cursor", "and others"), ("Antigravity", "and others")]
AGENT_COLS = [
    ("AI agents screen the literature",
     "Agents read papers and evaluate individual contrasts directly against your protocol.",
     "AI agents"),
    ("No API keys",
     "Nothing extra to configure, no keys to manage, and no separate per-token billing.",
     "no API keys"),
    ("No new subscription",
     "Runs inside the coding-agent subscription you already use for research or code.",
     "new subscription"),
]


def s_agent(ctx, t):
    light_page(ctx, progress=_PROGRESS)
    heading(ctx, "It runs inside the coding agent you already use.", t)

    # Plain typographic agent list (zero capsule chips)
    lab = rise(t, c("agent", "coding agent", -0.2), 0.45)
    text(ctx, "Compatible with", 120, 178, 23, FONT_SANS, MUTED, lab)
    x = 320
    for i, (name, phrase) in enumerate(AGENTS):
        k = rise(t, c("agent", phrase) + (0.20 if name == "Antigravity" else 0), 0.4)
        if i > 0:
            text(ctx, "·", x, 176, 26, FONT_MED, DIM, k)
            x += 30
        w, _ = text(ctx, name, x, 176, 26, FONT_BOLD, CERULEAN, k)
        x += w + 22

    # Crisp horizontal rule + 3 open editorial columns separated by 1 px vertical hairlines
    hrule(ctx, 120, 264, 1680, LINE, rise(t, 0.3, 0.5))
    cw, gap = 520, 60
    for i, (title, body, phrase) in enumerate(AGENT_COLS):
        k = rise(t, c("agent", phrase, -0.15), 0.5)
        cx = 120 + i * (cw + gap)
        if i > 0:
            vrule(ctx, cx - gap / 2, 316, 360, LINE, k)
        hrule(ctx, cx, 326, 42 * k, BLUE if i == 0 else ORANGE, k, 3)
        text(ctx, title, cx, 358 + 10 * (1 - k), 34, FONT_BOLD, INK, k, width=cw - 20, spacing=1.15)
        text(ctx, body, cx, 464 + 10 * (1 - k), 25, FONT_SANS, MUTED, k, width=cw - 20, spacing=1.32)


# --------------------------------------------------------------------------- #
# 6. Continuous 5-step Walkthrough (Describe -> Plan -> Register -> Pilot -> Run)
# --------------------------------------------------------------------------- #

RAIL = ["Describe", "Plan", "Register", "Pilot", "Run"]
WALK = [
    ("Describe your review", "Start in plain language inside your coding agent."),
    ("Plan it together", "Choose where to search, which populations to include, and which meta-analyses to run."),
    ("Register the protocol", "Numbered criteria locked in before any paper is screened."),
    ("Pilot and refine", "Test the criteria on a small random sample, inspect each call beside its evidence, and amend as needed."),
    ("Run the full review", "Screen the literature, select matching contrasts or analyses, and build your consensus maps."),
]
PX, PY, PW, PH = 790, 246, 1010, 700
PROMPT = "I want to run a meta-analysis on emotion regulation"
QUESTIONS = [
    ("Where should the studies come from?", "NeuroStore", "where to search"),
    ("Which populations should be included?", "Healthy and clinical", "which populations"),
    ("Which meta-analyses should it produce?", "Down-regulation · Up-regulation · Maintain", "which meta-analyses"),
]
CRITERIA = [
    ("Meta-analyses", "", "down_regulation · up_regulation · maintain"),
    ("Inclusion", "I1–I4", "Human task fMRI · instructed regulation or maintain · whole-brain peaks"),
    ("Exclusion", "E1–E4", "ROI-only results · reviews · empathy tasks · non-fMRI modalities"),
]
FUNNEL = [
    ("studies found in NeuroStore", 1847),
    ("passed abstract screening", 628),
    ("studies included", 153),
]


def rail(ctx, t, active, t_on):
    x0, x1, y = 260, 1520, 120
    xs = [lerp(x0, x1, i / (len(RAIL) - 1)) for i in range(len(RAIL))]
    rgba(ctx, LINE)
    ctx.set_line_width(3)
    ctx.move_to(x0, y)
    ctx.line_to(x1, y)
    ctx.stroke()
    k = rise(t, t_on, 0.5)
    reach = xs[active] if active == 0 else lerp(xs[active - 1], xs[active], k)
    rgba(ctx, BLUE)
    ctx.move_to(x0, y)
    ctx.line_to(reach, y)
    ctx.stroke()
    for i, name in enumerate(RAIL):
        done, cur = i < active, i == active
        r = 22 + (3 * k if cur else 0)
        ctx.arc(xs[i], y, r, 0, 2 * math.pi)
        rgba(ctx, BLUE if done or cur else PAPER)
        ctx.fill_preserve()
        rgba(ctx, BLUE if done or cur else LINE)
        ctx.set_line_width(2.5)
        ctx.stroke()
        if done:
            check(ctx, xs[i], y + 1, 18, WHITE, 1, 3.8)
        else:
            text(ctx, str(i + 1), xs[i], y - 15, 22, FONT_BOLD, WHITE if cur else DIM, 1, "center")
        text(ctx, name, xs[i], y + 34, 21, FONT_BOLD if cur else FONT_MED, INK if done or cur else DIM,
             1, "center")


def walk_text(ctx, i, a):
    title, body = WALK[i]
    _, th = text(ctx, tight(title, -800), 120, 290 + 10 * (1 - a), 46, FONT_SERIF, INK, a, width=610, spacing=1.08)
    _, bh = text(ctx, body, 120, 290 + th + 24, 26, FONT_SANS, MUTED, a, width=590, spacing=1.28)
    return 290 + th + 24 + bh


def chat_window(ctx, a):
    card(ctx, PX, PY, PW, PH, a, r=12, lift=True)
    rgba(ctx, rgb("#eef3f8"), a)
    rrect(ctx, PX + 1, PY + 1, PW - 2, 46, 11)
    ctx.fill()
    ctx.rectangle(PX + 1, PY + 24, PW - 2, 24)
    ctx.fill()
    for i in range(3):
        rgba(ctx, DIM, 0.42 * a)
        ctx.arc(PX + 24 + i * 19, PY + 23, 5.5, 0, 2 * math.pi)
        ctx.fill()
    text(ctx, "Your coding agent", PX + PW / 2, PY + 12, 18, FONT_MED, MUTED, a, "center")
    text(ctx, "./emotion_regulation", PX + PW - 24, PY + 13, 17, FONT_MONO, DIM, a, "right")


def chat_input(ctx, s, a, live=True):
    x, y, w, h = PX + 28, PY + PH - 86, PW - 56, 60
    rrect(ctx, x, y, w, h, 10)
    rgba(ctx, WHITE, a)
    ctx.fill_preserve()
    rgba(ctx, BLUE if live else LINE, a)
    ctx.set_line_width(1.8)
    ctx.stroke()
    text(ctx, esc(s) if s else "Describe a review…", x + 20, y + 16, 23, FONT_SANS, INK if s else DIM, a)
    rgba(ctx, BLUE, a)
    rrect(ctx, x + w - 50, y + 8, 42, 42, 8)
    ctx.fill()
    arrow(ctx, x + w - 29, y + 40, x + w - 29, y + 20, WHITE, a, 2.8, 9)


def bubble(ctx, s, y, a, size=23):
    w, h = text_size(ctx, esc(s), size, FONT_SANS, PW - 220)
    x = PX + PW - 38 - w - 40
    rrect(ctx, x, y, w + 40, h + 24, 12)
    rgba(ctx, TINT, a)
    ctx.fill()
    text(ctx, esc(s), x + 20, y + 12, size, FONT_SANS, INK, a, width=PW - 220)
    return h + 24


def s_walk(ctx, t):
    light_page(ctx, progress=_PROGRESS)
    starts = [0.0, c("plan", None, -0.25), c("protocol", None, -0.25),
              c("pilot", None, -0.25), c("run", None, -0.25)]
    active = max(i for i, s in enumerate(starts) if t >= s)
    rail(ctx, t, active, starts[active])
    nxt = starts[active + 1] if active + 1 < len(starts) else 1e9
    a = min(rise(t, starts[active] + 0.04, 0.35), fall(t, nxt - 0.25, 0.25))
    yb = walk_text(ctx, active, a)

    if active < 3:
        chat_window(ctx, 1.0 if active else rise(t, 0.15, 0.45))
    top = PY + 72
    send = c("plan", None, -0.45)

    if active == 0:
        s = typed(PROMPT, t, c("chat", "describe"), 30)
        done = t >= send
        chat_input(ctx, "" if done else s + (caret(t) if t > c("chat", "describe") else ""),
                   rise(t, 0.15, 0.45), not done)
        if done:
            bubble(ctx, PROMPT, top + 10 * (1 - rise(t, send, 0.25)), rise(t, send, 0.25))

    elif active == 1:
        bh = bubble(ctx, PROMPT, top, 1.0)
        chat_input(ctx, "", 1.0, False)
        y = top + bh + 22
        k0 = rise(t, starts[1] + 0.12, 0.4)
        text(ctx, "I'll set up <span font_family='Roboto Mono'>./emotion_regulation</span>. A few questions first:",
             PX + 38, y, 22, FONT_SANS, INK, a * k0)
        y += 52
        for i, (q, ans, phrase) in enumerate(QUESTIONS):
            k = a * rise(t, c("plan", phrase, -0.15), 0.4)
            text(ctx, f"{i + 1}.", PX + 40, y + 2, 23, FONT_BOLD, BLUE, k)
            text(ctx, q, PX + 76, y + 2, 24, FONT_MED, INK, k)
            ka = a * rise(t, c("plan", phrase, 0.35), 0.35)
            text(ctx, f"→  {ans}", PX + 76, y + 40, 22, FONT_BOLD, CERULEAN, ka)
            y += 102

    elif active == 2:
        chat_input(ctx, "", 1.0, False)
        k0 = a * rise(t, starts[2] + 0.12, 0.4)
        x, y, w = PX + 38, top, PW - 76
        card(ctx, x, y, w, 274, k0, r=8, fill=rgb("#f6f9fc"), border=LINE, lift=False)
        for i, (name, code, body) in enumerate(CRITERIA):
            ry = y + 22 + i * 86
            if i > 0:
                hrule(ctx, x + 24, ry - 14, w - 48, LINE, k0, 1.0)
            text(ctx, name, x + 26, ry, 22, FONT_BOLD, INK, k0)
            if code:
                text(ctx, code, x + 26, ry + 30, 18, FONT_MONO, MUTED, k0)
            text(ctx, body, x + 206, ry, 22, FONT_MONO if not code else FONT_SANS,
                 MUTED if code else CERULEAN, k0, width=w - 232, spacing=1.18)
        ok = c("protocol", "locked into", -0.3)
        bubble(ctx, "Looks good. Register it.", y + 296 + 10 * (1 - rise(t, ok, 0.3)), a * rise(t, ok, 0.3))
        r = a * rise(t, c("protocol", "registered protocol"), 0.4)
        by = y + 372
        card(ctx, x, by, w, 84, r, r=8, fill=rgb("#edf7f1"), border=GREEN, lift=False)
        lock(ctx, x + 46, by + 40, 40, GREEN, r)
        text(ctx, "Protocol v1 registered", x + 88, by + 13, 27, FONT_BOLD, GREEN, r)
        text(ctx, "Locked before any paper is screened.", x + 88, by + 48, 20, FONT_SANS, MUTED, r)

    elif active == 3:
        # Left: clean editorial stat + amendment line (zero card box, zero orange pill)
        tag = a * rise(t, c("pilot", "forty studies", -0.25), 0.45)
        hrule(ctx, 120, yb + 36, 560, LINE, tag)
        text(ctx, "Pilot: ~40 studies", 120, yb + 62, 34, FONT_BOLD, CERULEAN, tag)
        text(ctx, "40 abstracts · 8 full study records sampled", 120, yb + 110, 22, FONT_SANS, MUTED, tag)

        amd = a * rise(t, c("pilot", "amend the protocol", -0.2), 0.45)
        hrule(ctx, 120, yb + 168, 560, LINE, amd)
        text(ctx, "Rule edits are logged as versioned amendments (v1 → v2).",
             120, yb + 190, 22, FONT_MED, ORANGE, amd, width=590, spacing=1.24)

        # Right: real Review Page screenshot + evidence highlight + Agree/Disagree zoom
        b = a * rise(t, starts[3] + 0.1, 0.5)
        _, to = browser(ctx, "docs_review-page-decision.png", PX, PY, PW, "localhost  ·  review page", b)
        ev = a * rise(t, c("pilot", "beside its evidence", -0.2), 0.45) * fall(t, c("pilot", "assess", -0.15), 0.35)
        x0, y0 = to(832, 622)
        x1, y1 = to(2118, 1250)
        rrect(ctx, x0, y0, x1 - x0, y1 - y0, 8)
        rgba(ctx, ORANGE, ev)
        ctx.set_line_width(4.5)
        ctx.stroke()
        z = a * rise(t, c("pilot", "assess", -0.1), 0.45)
        zw, zx, zy = 680, PX + PW - 710, PY + PH - 134 + 12 * (1 - z)
        shadow(ctx, zx - 12, zy - 12, zw + 24, 108, 12, z, 1.5)
        rrect(ctx, zx - 12, zy - 12, zw + 24, 108, 12)
        rgba(ctx, WHITE, z)
        ctx.fill_preserve()
        rgba(ctx, ORANGE, z)
        ctx.set_line_width(3.5)
        ctx.stroke()
        paste(ctx, "docs_review-page-decision.png", zx, zy, zw, z, crop=(1508, 1336, 664, 86))

    else:
        # Step 5: Run — streamlined funnel -> real results overlay (no decorative blue pill)
        sub_k = a * rise(t, c("run", "full review", 0.2), 0.45)
        hrule(ctx, 120, yb + 34, 540, LINE, sub_k)
        text(ctx, "Completed in a fraction of the time of a manual review.",
             120, yb + 58, 23, FONT_MED, CERULEAN, sub_k, width=540, spacing=1.24)

        swap = c("run", "building your maps", -0.25)
        f = a * fall(t, swap, 0.35)
        text(ctx, "Emotion regulation example", PX, PY + 14, 23, FONT_MED, MUTED,
             f * rise(t, starts[4] + 0.15, 0.4))
        t0s = [c("run", "screening papers", -0.1), c("run", "screening papers", 0.55),
               c("run", "reported contrasts")]
        for i, (label, val) in enumerate(FUNNEL):
            k = rise(t, t0s[i], 0.6)
            bw = max(14, 920 * val / FUNNEL[0][1] * k)
            by = PY + 72 + i * 100
            rrect(ctx, PX, by, bw, 66, 8)
            rgba(ctx, BLUE if i == 2 else mix(BLUE, WHITE, 0.42), f * clamp(k * 2))
            ctx.fill()
            s = f"<b>{int(round(val * ease(k))):,}</b>  {label}"
            inside = 920 * val / FUNNEL[0][1] > 560
            text(ctx, s, PX + 24 if inside else PX + bw + 20, by + 16, 26, FONT_SANS,
                 WHITE if inside else INK, f * (clamp((k - 0.55) / 0.3) if inside else clamp(k * 1.5)))
        k_sel = rise(t, c("run", "reported contrasts", 0.55), 0.45)
        text(ctx, "<b>299</b> reported contrasts selected  →  <b>3</b> consensus maps",
             PX, PY + 72 + 3 * 100 + 8, 26, FONT_SANS, INK, f * k_sel)

        b = a * rise(t, swap + 0.15, 0.55)
        browser(ctx, "docs_results-overlay.png", PX, PY + 12 * (1 - b), PW, "localhost  ·  results", b)


# --------------------------------------------------------------------------- #
# 7. Why it's better: Custom criteria + Individual contrasts (flat editorial)
# --------------------------------------------------------------------------- #

STUDY_ROWS = [
    ("Main effect of regulation (ANOVA)", 11),
    ("Increase > maintain", 7),
    ("Decrease > maintain", 6),
    ("Conjunction", 6),
    ("Increase > decrease", 2),
    ("Ventral striatum (PPI)", 6),
    ("Amygdala (PPI)", 2),
]
DECISIONS = [
    ("Excluded · omnibus effect", RED),
    ("Up-regulation", BLUE),
    ("Down-regulation", BLUE),
    ("Excluded · conjunction", RED),
    ("Excluded · no baseline", RED),
    ("Excluded · connectivity", RED),
    ("Excluded · connectivity", RED),
]
MAP_OF_ROW = {1: "up_regulation", 2: "down_regulation"}
ROW_Y0, ROW_DY = 144, 54


def s_example(ctx, t):
    light_page(ctx, progress=_PROGRESS)
    heading(ctx, "Custom criteria, applied contrast by contrast.", t)

    # Plain inline typographic rule summary (no rounded capsule chips)
    rc = rise(t, c("example", "applies your criteria", -0.2), 0.45)
    rx = 120
    text(ctx, "Criteria:", rx, 146, 21, FONT_BOLD, MUTED, rc)
    rx += 102
    rules = [("I2", "Instructed regulation task", GREEN),
             ("I4", "Whole-brain peak coordinates", GREEN),
             ("E1", "Exclude ROI-only results", RED)]
    for i, (code, lbl, col) in enumerate(rules):
        if i > 0:
            text(ctx, "·", rx, 146, 21, FONT_MED, DIM, rc)
            rx += 24
        cw, _ = text(ctx, code, rx, 146, 21, FONT_BOLD, col, rc)
        rx += cw + 10
        lw, _ = text(ctx, lbl, rx, 146, 21, FONT_SANS, INK, rc)
        rx += lw + 22

    # Flat crisp table card for Li et al., 2018
    x, y, w = 120, 206, 670
    h = ROW_Y0 + len(STUDY_ROWS) * ROW_DY + 16
    a = rise(t, c("example", "individual analyses", -0.3), 0.5)
    card(ctx, x, y, w, h, a, r=10, fill=WHITE, border=LINE, lift=False)
    text(ctx, "Li et al., 2018", x + 30, y + 22, 27, FONT_BOLD, INK, a)
    text(ctx, "The cognitive up- and down-regulation of positive emotion", x + 30, y + 58, 20, FONT_SANS, MUTED, a)
    hrule(ctx, x + 24, y + 96, w - 48, LINE, a, 1.0)
    text(ctx, "Reported contrasts / analyses", x + 30, y + 106, 18, FONT_BOLD, MUTED, a)
    text(ctx, "Peaks", x + w - 32, y + 106, 18, FONT_BOLD, MUTED, a, "right")

    when = {1: c("example", "one to up-regulation"), 2: c("example", "one to down-regulation")}
    rest = [i for i in range(len(STUDY_ROWS)) if i not in when]
    for n, i in enumerate(rest):
        when[i] = c("example", "excludes the other five") + n * 0.16
    sweep = c("example", "Out of seven")
    maps = {"up_regulation": (268, "Up-regulation map"), "down_regulation": (556, "Down-regulation map")}

    for i, (label, peaks) in enumerate(STUDY_ROWS):
        ry = y + ROW_Y0 + i * ROW_DY
        mid = ry + 15
        col = DECISIONS[i][1]
        k = rise(t, when[i], 0.4)
        counted = rise(t, sweep + i * 0.10, 0.25) * fall(t, sweep + 1.35, 0.4)
        if counted > 0 or k > 0:
            rrect(ctx, x + 16, ry - 9, w - 32, 46, 6)
            rgba(ctx, col if k > 0 else BLUE, 0.09 * max(counted, k))
            ctx.fill()
        text(ctx, esc(label), x + 30, ry, 22, FONT_SANS, INK if i in MAP_OF_ROW or k == 0 else MUTED, a)
        text(ctx, str(peaks), x + w - 32, ry + 1, 20, FONT_SANS, MUTED, a, "right")

        # Clean arrow + flat typographic status label (no stacked pill buttons)
        arrow(ctx, x + w + 14, mid, lerp(x + w + 14, x + w + 62, k), mid, col, 0.85 * k, 2.2, 10)
        is_keep = i in MAP_OF_ROW
        lbl_col = CERULEAN if is_keep else RED
        text(ctx, DECISIONS[i][0], x + w + 78, ry + 1, 22, FONT_BOLD if is_keep else FONT_SANS,
             lbl_col, k * (1.0 if is_keep else 0.88))
        if is_keep:
            by = maps[MAP_OF_ROW[i]][0]
            arrow(ctx, x + w + 290, mid, 1340, by + 104, BLUE, k * 0.85, 2.5, 11)

    for key, (by, label) in maps.items():
        m = rise(t, when[1 if key == "up_regulation" else 2] + 0.22, 0.6)
        card(ctx, 1352, by - 40, 448, 260, m, r=10, fill=WHITE, border=LINE, lift=False)
        text(ctx, label, 1380, by - 22, 23, FONT_BOLD, CERULEAN, m)
        brain(ctx, f"synthesizer_{key}_lateral", 1434, by + 14, 276, m)

    # Bottom flat editorial takeaway strip (no drop-shadow card, no cartoon circle icon)
    q = rise(t, c("example", "excludes the other five", 0.55), 0.5)
    yy = 880
    hrule(ctx, 120, yy, 1680, RED, 0.35 * q, 1.5)
    cross(ctx, 134, yy + 36, 16, RED, q, 3.2)
    text(ctx, "A keyword-based synthesis pools all seven contrasts into a single map.",
         164, yy + 20, 25, FONT_MED, INK, q)


# --------------------------------------------------------------------------- #
# 8. Results: Emotion regulation maps + editorial NeuroMetaBench summary band
# --------------------------------------------------------------------------- #

SCORES = json.loads((ASSETS / "map_scores.json").read_text())["down_regulation"]
with open(ASSETS / "fig4_points.csv") as fh:
    FIG4 = [(float(r["baseline_r2"]), float(r["pipeline_r2"])) for r in csv.DictReader(fh)]


def s_maps(ctx, t):
    light_page(ctx, progress=_PROGRESS)
    heading(ctx, "Closer to published expert meta-analyses.", t)

    cols = [
        ("Synthesizer", "synthesizer_down_regulation", CERULEAN, SCORES["synthesizer"], c("maps", "The result")),
        ("Expert meta-analysis", "reference_decrease", ORANGE, None, c("maps", "the expert map", -0.35)),
        ("Keyword-based", "baseline_all", GREY, SCORES["keyword"], c("maps", "keyword-based", -0.15)),
    ]
    for i, (label, name, col, score, t0) in enumerate(cols):
        k = rise(t, t0, 0.65)
        cx = 400 + i * 560
        text(ctx, label, cx, 160, 29, FONT_BOLD, col, k, "center")
        hrule(ctx, cx - 32, 206, 64, col, k, 3)
        brain(ctx, f"{name}_lateral", cx - 185, 228 + 10 * (1 - k), 370, k)
        brain(ctx, f"{name}_medial", cx - 148, 504 + 10 * (1 - k), 296, k)
        if score:
            d = rise(t, t0 + 0.5, 0.5)
            text(ctx, "Agreement with expert map", cx, 718, 19, FONT_SANS, MUTED, d, "center")
            text(ctx, f"Dice <b>{score['dice']:.2f}</b>   ·   r = <b>{score['r']:.2f}</b>",
                 cx, 746, 28, FONT_MED, col if i == 0 else INK, d, "center")
        else:
            d = rise(t, t0 + 0.4, 0.5)
            text(ctx, "Published reference (down-regulation)", cx, 718, 19, FONT_SANS, MUTED, d, "center")
            text(ctx, "Morawetz et al., 2022", cx, 746, 26, FONT_MED, INK, d, "center")

    # Quiet editorial NeuroMetaBench summary band (no floating glowing dark widget, no r^2 pill)
    wins, n = sum(1 for b, p in FIG4 if p > b), len(FIG4)
    pm, bm = sum(p for _, p in FIG4) / n, sum(b for b, _ in FIG4) / n
    nb = rise(t, c("maps", "Neuro-Meta-Bench", -0.2), 0.55)
    by = 826
    rgba(ctx, SURFACE, nb)
    ctx.rectangle(120, by, 1680, 128)
    ctx.fill()
    hrule(ctx, 120, by, 1680, LINE, nb, 1.5)
    hrule(ctx, 120, by + 128, 1680, LINE, nb, 1.5)

    text(ctx, f"{wins} of {n}", 156, by + 24, 56, FONT_SERIF, CERULEAN, nb)
    vrule(ctx, 376, by + 24, 80, LINE, nb, 1.5)
    text(ctx, "NeuroMetaBench validation", 412, by + 26, 26, FONT_BOLD, INK, nb)
    text(ctx, "Closer to published expert maps than search-only automation across 8 independent reviews.",
         412, by + 66, 22, FONT_SANS, MUTED, nb)
    # Right-aligned tabular metric (no capsule pill)
    text(ctx, f"{pm:.2f} vs {bm:.2f}", 1764, by + 26, 34, FONT_BOLD, INK, nb, "right")
    text(ctx, "Mean r² with expert maps", 1764, by + 72, 20, FONT_SANS, MUTED, nb, "right")


# --------------------------------------------------------------------------- #
# 9. Finale: Try it now. (clean deep navy, no kicker, no unclickable URL pill)
# --------------------------------------------------------------------------- #

TERM = [
    ("/plugin marketplace add neurostuff/synthesizer", "Marketplace added"),
    ("/plugin install synthesizer@synthesizer", "Synthesizer installed"),
    ("Plan a meta-analysis of emotion regulation", None),
]
CPS = 38


def s_cta(ctx, t):
    dark_page(ctx, band=170, progress=_PROGRESS)
    k = rise(t, 0.10, 0.5)
    text(ctx, tight("Try it now.", -1400), 120, 108 + 10 * (1 - k), 86, FONT_SERIF, WHITE, k)

    # Left: clean dark Claude Code terminal
    a = rise(t, 0.30, 0.6)
    x, y, w, h = 120, 246, 1060, 444
    rrect(ctx, x, y, w, h, 12)
    rgba(ctx, rgb("#06101c"), a)
    ctx.fill_preserve()
    rgba(ctx, WHITE, 0.16 * a)
    ctx.set_line_width(1.5)
    ctx.stroke()
    for i in range(3):
        rgba(ctx, WHITE, 0.25 * a)
        ctx.arc(x + 28 + i * 20, y + 26, 5.5, 0, 2 * math.pi)
        ctx.fill()
    text(ctx, "Claude Code", x + w / 2, y + 14, 18, FONT_MED, rgb("#8ba3ba"), a, "center")
    hrule(ctx, x + 1, y + 50, w - 2, WHITE, 0.08 * a, 1.0)

    starts = [c("cta", "add the plugin", -0.35)]
    starts.append(starts[0] + len(TERM[0][0]) / CPS + 0.65)
    starts.append(max(c("cta", "describe your first"), starts[1] + len(TERM[1][0]) / CPS + 0.65))
    ly = y + 86
    for i, (cmd, done) in enumerate(TERM):
        if t < starts[i]:
            if i == 0:
                text(ctx, "&gt;", x + 38, ly, 26, FONT_MONO, ORANGE_L, a)
                text(ctx, caret(t), x + 74, ly, 26, FONT_MONO, WHITE, a)
            break
        s = typed(cmd, t, starts[i], CPS)
        end = starts[i] + len(cmd) / CPS
        live = t < end + (0.28 if done else 1e9)
        text(ctx, "&gt;", x + 38, ly, 26, FONT_MONO, ORANGE_L, a)
        text(ctx, esc(s) + (caret(t) if live else ""), x + 74, ly, 26, FONT_MONO, WHITE, a)
        ly += 52
        if done:
            d = rise(t, end + 0.22, 0.25)
            check(ctx, x + 84, ly + 15, 17, rgb("#6fd08c"), a * d, 3.6)
            text(ctx, done, x + 110, ly, 23, FONT_MONO, rgb("#6fd08c"), a * d)
            ly += 64

    text(ctx, "Also works in Codex, Gemini CLI, Cursor, and Antigravity.", 124, 724, 24, FONT_SANS, WHITE, 0.78 * a)

    # Right: Concept A mark + Synthesizer + clean typographic URL (no fake button pill)
    r = rise(t, 0.45, 0.7)
    cx = 1525
    family_icon(ctx, "synthesizer", cx, 356 + 10 * (1 - r), 184, r, ring=mix(BLUE_L, WHITE, 0.25))
    text(ctx, tight("Synthesizer", -1100), cx, 478, 56, FONT_SERIF, WHITE, r, "center")
    text(ctx, "Free and open source", cx, 558, 24, FONT_SANS, WHITE, 0.78 * r, "center")
    u = rise(t, c("cta", "free and open source", 0.2), 0.5)
    label = "neurostuff.github.io/synthesizer"
    tw, _ = text_size(ctx, label, 28, FONT_MED)
    text(ctx, label, cx, 626, 28, FONT_MED, mix(BLUE_L, WHITE, 0.35), u, "center")
    hrule(ctx, cx - tw / 2, 666, tw, BLUE_L, 0.65 * u, 2.0)

    fb = rise(t, 0.7, 0.6)
    family_band(ctx, H - 85, fb, fb, fb, size=62)


# --------------------------------------------------------------------------- #
# Schedule (9 scenes, ~2:05-2:12)
# --------------------------------------------------------------------------- #

FADE = 0.45
PLAN = [
    ("title", s_title, ["title"], 1.1, 1.3, 0),
    ("compose", s_compose, ["compose"], 0.6, 0.9, 0),
    ("auto", s_auto, ["auto"], 0.6, 0.9, 0),
    ("intro", s_intro, ["intro"], 0.7, 1.1, 0),
    ("agent", s_agent, ["agent"], 0.6, 0.9, 0),
    ("walk", s_walk, ["chat", "plan", "protocol", "pilot", "run"], 0.6, 1.1, 0.55),
    ("example", s_example, ["example"], 0.6, 1.6, 0),
    ("maps", s_maps, ["maps"], 0.6, 1.6, 0),
    ("cta", s_cta, ["cta"], 0.6, 2.4, 0),
]

SCENES, CUES = [], []
_t = 0.0
for _name, _fn, _keys, _lead, _tail, _gap in PLAN:
    _at = _lead
    for _k in _keys:
        ST[_k] = _at
        CUES.append((_t + _at, _k))
        _at += speech(_k) + _gap
    _dur = _at - _gap + _tail
    SCENES.append((_name, _t, _t + _dur, _fn))
    _t += _dur - FADE
DURATION = SCENES[-1][2]


def render(t):
    global _PROGRESS
    _PROGRESS = clamp(t / max(1e-6, DURATION))
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    live = [s for s in SCENES if s[1] <= t < s[2]]
    for i, (_, t0, _, fn) in enumerate(live):
        if i == 0:
            fn(ctx, t - t0)
        else:
            ctx.push_group()
            fn(ctx, t - t0)
            ctx.pop_group_to_source()
            ctx.paint_with_alpha(ease((t - t0) / FADE))
    out = 1 - ease((t - (DURATION - 0.9)) / 0.9)
    if out < 1:
        rgba(ctx, DARK_BAND, 1 - out)
        ctx.paint()
    surf.flush()
    return bytes(surf.get_data())


def frame(i):
    return render(i / FPS)


def mix_narration(out: Path) -> None:
    rate = 48000
    track = bytearray(2 * int(round(DURATION * rate)))
    for at, key in CUES:
        clip = _active_clip(key)
        pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(AUDIO / clip["file"]), "-af",
                              f"aresample={rate}", "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"],
                             capture_output=True, check=True).stdout
        offset = 2 * int(round(at * rate))
        pcm = pcm[:len(track) - offset]
        track[offset:offset + len(pcm)] = pcm
    raw = out.with_suffix(".wav")
    with wave.open(str(raw), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(rate)
        fh.writeframes(bytes(track))
    target = "I=-16:TP=-1.5:LRA=11"
    probe = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(raw), "-af",
                            f"loudnorm={target}:print_format=json", "-f", "null", "-"],
                           capture_output=True, text=True, check=True).stderr
    m = json.loads(probe[probe.rindex("{"):probe.rindex("}") + 1])
    second = (f"loudnorm={target}:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
              f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
              f"offset={m['target_offset']}:linear=true")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-af", second, "-ar", str(rate), "-ac", "2",
                    "-c:a", "aac", "-b:a", "192k", str(out)], check=True)
    raw.unlink()


def still(t, path, scale=1.0):
    data = render(t)
    surf = cairo.ImageSurface.create_for_data(bytearray(data), cairo.FORMAT_ARGB32, W, H)
    if scale != 1.0:
        small = cairo.ImageSurface(cairo.FORMAT_ARGB32, int(W * scale), int(H * scale))
        sc = cairo.Context(small)
        sc.scale(scale, scale)
        sc.set_source_surface(surf, 0, 0)
        sc.get_source().set_filter(cairo.FILTER_BEST)
        sc.paint()
        surf = small
    surf.write_to_png(str(path))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--still", type=float, nargs="*", help="render these times (s) to PNG instead")
    ap.add_argument("--at", nargs="*", help="render stills at scene:seconds, e.g. example:9 (end = last frame)")
    ap.add_argument("--schedule", action="store_true", help="print scene and narration times")
    ap.add_argument("--scale", type=float, default=1.0, help="scale stills by this factor")
    ap.add_argument("--out", type=Path, default=HERE / "synthesizer_intro.mp4")
    ap.add_argument("--still-dir", type=Path, default=HERE / "stills")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--silent", action="store_true", help="leave the narration out")
    args = ap.parse_args()
    if args.schedule:
        cues = dict((k, at) for at, k in CUES)
        for name, t0, t1, _ in SCENES:
            print(f"{t0:7.2f} - {t1:7.2f}  {name}")
        print(json.dumps({"duration": round(DURATION, 2), "cues": {k: round(v, 2) for k, v in cues.items()}}))
        return
    if args.still or args.at:
        args.still_dir.mkdir(exist_ok=True)
        jobs = [(t, f"still_{t:07.2f}.png") for t in args.still or []]
        for spec in args.at or []:
            name, _, off = spec.partition(":")
            t0, t1 = next((s[1], s[2]) for s in SCENES if s[0] == name)
            t = t1 - FADE - 0.05 if off == "end" else t0 + float(off)
            jobs.append((t, f"{name}_{off}.png"))
        for t, fname in jobs:
            still(t, args.still_dir / fname, args.scale)
        print(f"duration {DURATION:.1f}s; wrote {len(jobs)} stills to {args.still_dir}")
        return
    narrated = all(_active_clip(k) for _, k in CUES) and not args.silent
    video = args.out.with_suffix(".video.mp4") if narrated else args.out
    n = int(DURATION * FPS)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool(args.workers) as pool:
        for i, data in enumerate(pool.imap(frame, range(n), chunksize=8)):
            enc.stdin.write(data)
            if i % (FPS * 10) == 0:
                print(f"{i / FPS:5.1f}s / {DURATION:.1f}s", file=sys.stderr, flush=True)
    enc.stdin.close()
    if enc.wait():
        sys.exit(1)
    if narrated:
        track = args.out.with_suffix(".m4a")
        mix_narration(track)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-i", str(track), "-map", "0:v",
                        "-map", "1:a", "-c", "copy", "-movflags", "+faststart", str(args.out)], check=True)
        video.unlink()
        track.unlink()
    print(f"wrote {args.out} ({DURATION:.1f}s, {'narrated' if narrated else 'silent'})", file=sys.stderr)


if __name__ == "__main__":
    main()
