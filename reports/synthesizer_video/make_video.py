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
# 2. Manual + Neurosynth Compose (one figure, one screenshot, one picture of the workload)
# --------------------------------------------------------------------------- #

def s_compose(ctx, t):
    light_page(ctx, progress=_PROGRESS)
    heading(ctx, "Manual meta-analysis is rigorous, but slow.", t)

    lx = 120
    # The cost, as one number
    t0 = c("compose", "over a thousand hours", -0.2)
    p = rise(t, t0, 0.5)
    hours = int(round(1000 * ease(clamp((t - t0) / 1.0))))
    text(ctx, tight(f"{hours:,}+", -2400), lx - 6, 152 + 8 * (1 - p), 150, FONT_BOLD, CERULEAN, p)
    text(ctx, "hours by hand, for one meta-analysis", lx, 346 + 8 * (1 - p), 30, FONT_SANS, MUTED, p)

    # The workload: every tile is a paper; they turn blue one at a time
    g0 = c("compose", "screening hundreds", -0.35)
    cols, rows, tw, th, gx, gy = 18, 9, 23, 33, 10.5, 13
    gy0 = 482
    cap = rise(t, g0, 0.45)
    text(ctx, "Hundreds of papers to screen yourself", lx, gy0 - 44, 24, FONT_SANS, MUTED, cap)
    screened = int(max(0.0, t - g0 - 0.7) * 1.5)
    for i in range(cols * rows):
        k = rise(t, g0 + (i % cols) * 0.018 + (i // cols) * 0.045, 0.3)
        if k <= 0:
            continue
        x, y = lx + (i % cols) * (tw + gx), gy0 + (i // cols) * (th + gy)
        rrect(ctx, x, y, tw, th, 3)
        rgba(ctx, BLUE if i < screened else mix(LINE, DIM, 0.22), k)
        ctx.fill()
    v = rise(t, c("compose", "still a big commitment", -0.35), 0.5)
    text(ctx, "Still a big commitment", lx, gy0 + rows * (th + gy) + 14 + 8 * (1 - v), 34, FONT_BOLD, ORANGE, v)

    # Right: the real Compose site
    b = rise(t, c("compose", "Neurosynth Compose", -0.35), 0.7)
    bh, _ = browser(ctx, "site_compose_home.png", 770, 176 + 12 * (1 - b), 1030, "compose.neurosynth.org", b,
                    crop=(72, 0, 2736, 1800))
    family_icon(ctx, "compose", 792, 176 + bh + 46, 44, b, ring=LINE)
    text(ctx, "Neurosynth Compose", 828, 176 + bh + 28, 28, FONT_BOLD, INK, b)
    text(ctx, "guided manual meta-analysis", 1800, 176 + bh + 32, 23, FONT_SANS, MUTED, b, "right")


# --------------------------------------------------------------------------- #
# 3. Original automated Neurosynth (one upside, two downsides, nothing else)
# --------------------------------------------------------------------------- #

AUTO_POINTS = [
    ("A map for any term, in seconds", "a map in seconds", True),
    ("Keyword matching pulls in irrelevant papers", "keyword matching", False),
    ("Pooling every result mixes unrelated contrasts", "pooling every result", False),
]


def s_auto(ctx, t):
    light_page(ctx, progress=_PROGRESS)
    heading(ctx, "Automated meta-analysis is instant, but noisy.", t)

    b = rise(t, c("auto", "original Neurosynth", -0.3), 0.7)
    browser(ctx, "site_neurosynth_term.png", 120, 176 + 12 * (1 - b), 880, "neurosynth.org", b,
            crop=(260, 116, 1760, 1400))

    x, rw = 1080, 720
    text(ctx, "Neurosynth", x, 186, 40, FONT_BOLD, INK, b)
    text(ctx, "Yarkoni et al., 2011", x + rw, 200, 23, FONT_SANS, MUTED, b, "right")
    for i, (label, phrase, good) in enumerate(AUTO_POINTS):
        k = rise(t, c("auto", phrase, -0.2), 0.5)
        y = 276 + i * 232
        hrule(ctx, x, y, rw, LINE, k)
        if good:
            check(ctx, x + 20, y + 72 + 6 * (1 - k), 26, GREEN, k, 4.6)
        else:
            cross(ctx, x + 20, y + 72 + 6 * (1 - k), 24, RED, k, 4.6)
        text(ctx, label, x + 64, y + 44 + 6 * (1 - k), 38, FONT_MED if good else FONT_BOLD, INK, k,
             width=rw - 64, spacing=1.14)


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
# Screencast furniture: an app window, a pointer, tool rows
# --------------------------------------------------------------------------- #

LIGHTS = (rgb("#ff5f57"), rgb("#febc2e"), rgb("#28c840"))
SIDE_BG, BAR_BG, ROW_BG = rgb("#f3f6fa"), rgb("#e6ecf3"), rgb("#f7f9fc")
TOP = 46                         # title bar height


def app_window(ctx, x, y, w, h, a, title, sidebar=0):
    """A desktop app window: title bar with window buttons, optional sidebar."""
    if a <= 0:
        return
    shadow(ctx, x, y, w, h, 12, a, 1.6)
    rrect(ctx, x, y, w, h, 12)
    rgba(ctx, WHITE, a)
    ctx.fill()
    ctx.save()
    rrect(ctx, x, y, w, h, 12)
    ctx.clip()
    rgba(ctx, BAR_BG, a)
    ctx.rectangle(x, y, w, TOP)
    ctx.fill()
    if sidebar:
        rgba(ctx, SIDE_BG, a)
        ctx.rectangle(x, y + TOP, sidebar, h - TOP)
        ctx.fill()
    ctx.restore()
    hrule(ctx, x, y + TOP, w, LINE, a, 1.2)
    if sidebar:
        vrule(ctx, x + sidebar, y + TOP, h - TOP, LINE, a, 1.2)
    for i, col in enumerate(LIGHTS):
        rgba(ctx, col, a)
        ctx.arc(x + 26 + i * 22, y + TOP / 2, 6.5, 0, 2 * math.pi)
        ctx.fill()
    text(ctx, esc(title), x + w / 2, y + 12, 18, FONT_MED, MUTED, a, "center")
    rrect(ctx, x, y, w, h, 12)
    rgba(ctx, LINE, a)
    ctx.set_line_width(1.5)
    ctx.stroke()


def pointer(ctx, x, y, a=1.0, s=1.75):
    """The mouse pointer, tip at (x, y)."""
    if a <= 0:
        return
    pts = ((0, 0), (0, 17), (4.4, 13.2), (7.4, 20), (10, 18.8), (7, 12.2), (12.6, 12.2))
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(s, s)
    ctx.move_to(*pts[0])
    for pt in pts[1:]:
        ctx.line_to(*pt)
    ctx.close_path()
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    rgba(ctx, WHITE, a)
    ctx.set_line_width(2.6)
    ctx.stroke_preserve()
    rgba(ctx, (0.06, 0.08, 0.11), a)
    ctx.fill()
    ctx.restore()


def pointer_at(t, path):
    """Where the pointer is at t. path: (arrival time, x, y, seconds of travel), in time order."""
    x, y = path[0][1], path[0][2]
    for ta, xa, ya, travel in path[1:]:
        k = ease((t - (ta - travel)) / travel)
        x, y = lerp(x, xa, k), lerp(y, ya, k)
    return x, y


def click(ctx, t, t0, x, y):
    k = (t - t0) / 0.45
    if 0 <= k <= 1:
        rgba(ctx, BLUE, 0.6 * (1 - k))
        ctx.set_line_width(3)
        ctx.new_path()
        ctx.arc(x, y, 7 + 24 * k, 0, 2 * math.pi)
        ctx.stroke()


def spinner(ctx, cx, cy, r, t, color, a=1.0):
    if a <= 0:
        return
    ctx.save()
    rgba(ctx, color, a)
    ctx.set_line_width(max(2.4, r * 0.3))
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.new_path()
    ctx.arc(cx, cy, r, t * 6.5, t * 6.5 + 4.2)
    ctx.stroke()
    ctx.restore()


def tool_row(ctx, x, y, w, name, result, a, t, t_done, h=50, bar=None, mono=True):
    """One tool call: a spinner until t_done, then a green tick. `bar` is an optional 0..1 progress."""
    if a <= 0:
        return
    rrect(ctx, x, y, w, h, 8)
    rgba(ctx, ROW_BG, a)
    ctx.fill_preserve()
    rgba(ctx, LINE, a)
    ctx.set_line_width(1.2)
    ctx.stroke()
    d = rise(t, t_done, 0.25)
    spinner(ctx, x + 28, y + h / 2, 8, t, BLUE, a * (1 - d))
    check(ctx, x + 28, y + h / 2, 15, GREEN, a * d, 3.2)
    text(ctx, name, x + 56, y + h / 2 - 13, 20, FONT_MONO if mono else FONT_MED, INK, a)
    if bar is not None:
        bx, bw = x + 330, 360
        rrect(ctx, bx, y + h / 2 - 4, bw, 8, 4)
        rgba(ctx, LINE, a)
        ctx.fill()
        if bar > 0:
            rrect(ctx, bx, y + h / 2 - 4, max(8, bw * clamp(bar)), 8, 4)
            rgba(ctx, mix(BLUE, GREEN, d), a)
            ctx.fill()
    text(ctx, result, x + w - 22, y + h / 2 - 13, 20, FONT_SANS, MUTED, a, "right")


# --------------------------------------------------------------------------- #
# 5. Runs inside your coding agent: judges at work in a real-looking session
# --------------------------------------------------------------------------- #

AGENT_NAMES = [("Claude", "Claude Code", "Claude", 0.0), ("Codex", "Codex", "Codex", 0.0),
               ("Gemini", "Gemini CLI", "Gemini", 0.0), ("Cursor", "Cursor", "and others", 0.0),
               ("Antigravity", "Antigravity", "and others", 0.3)]
AGENT_POINTS = [
    ("Agents do the screening", "Isolated judges, one batch each.", None, 0.4, BLUE),
    ("No API keys", "Nothing to set up.", "no API keys", -0.15, ORANGE),
    ("No new subscription", "Runs on the plan you already have.", "new subscription", -0.15, ORANGE),
]
N_ABSTRACTS, BATCH = 1847, 40


def s_agent(ctx, t):
    light_page(ctx, progress=_PROGRESS)
    heading(ctx, "It runs inside the coding agent you already use.", t)

    # The agents, named as they are spoken; the window takes the name of the latest one
    times = [c("agent", ph) + sh for _, _, ph, sh in AGENT_NAMES]
    cur = max((i for i, tt in enumerate(times) if t >= tt), default=-1)
    lab = rise(t, c("agent", "coding agent", -0.2), 0.45)
    text(ctx, "Works in", 120, 166, 23, FONT_SANS, MUTED, lab)
    x = 236
    for i, (name, _, _, _) in enumerate(AGENT_NAMES):
        k = rise(t, times[i], 0.4)
        on = i == cur
        w, _ = text(ctx, name, x, 162, 27, FONT_BOLD, CERULEAN if on else INK, k * (1.0 if on else 0.7))
        if on:
            hrule(ctx, x, 200, w, CERULEAN, k, 3)
        x += w + 40

    wx, wy, ww, wh = 120, 232, 1100, 728
    a = rise(t, 0.2, 0.5)
    app_window(ctx, wx, wy, ww, wh, a, AGENT_NAMES[cur][1] if cur >= 0 else "Your coding agent")
    x0, w0 = wx + 44, ww - 88
    text(ctx, "Abstract screening", x0, wy + TOP + 26, 28, FONT_BOLD, INK, a)
    text(ctx, f"protocol v1  ·  {math.ceil(N_ABSTRACTS / BATCH)} batches", x0 + w0, wy + TOP + 33, 19, FONT_MONO,
         DIM, a, "right")

    ta = c("agent", None, 0.2)
    rows, total = [], 0
    for i in range(6):
        period = 2.3 + 0.41 * ((i * 5) % 6)
        prog = max(0.0, t - ta) / period + 0.17 * ((i * 3) % 5)
        batch, frac = int(prog), prog - int(prog)
        n = int(frac * BATCH)
        total += batch * BATCH + n
        rows.append((batch, frac, n))
    text(ctx, f"<b>{total:,}</b> of {N_ABSTRACTS:,} abstracts judged", x0, wy + TOP + 80, 22, FONT_SANS, MUTED, a)
    rrect(ctx, x0, wy + TOP + 124, w0, 8, 4)
    rgba(ctx, LINE, a)
    ctx.fill()
    rrect(ctx, x0, wy + TOP + 124, max(8, w0 * total / N_ABSTRACTS), 8, 4)
    rgba(ctx, BLUE, a)
    ctx.fill()

    y0, pitch = wy + TOP + 160, 86
    for i, (batch, frac, n) in enumerate(rows):
        y, cy = y0 + i * pitch, y0 + i * pitch + pitch / 2
        hrule(ctx, x0, y, w0, LINE, a, 1.0)
        if batch > 0 and frac < 0.16:
            check(ctx, x0 + 14, cy, 17, GREEN, a, 3.6)
        else:
            spinner(ctx, x0 + 14, cy, 9, t + i * 0.3, BLUE, a)
        text(ctx, f"Judge {i + 1}", x0 + 46, cy - 16, 24, FONT_BOLD, INK, a)
        text(ctx, f"batch {i + 1 + batch * 6:02d}", x0 + 176, cy - 12, 19, FONT_MONO, DIM, a)
        bx, bw = x0 + 330, 340
        rrect(ctx, bx, cy - 5, bw, 10, 5)
        rgba(ctx, LINE, a)
        ctx.fill()
        if frac > 0.01:
            rrect(ctx, bx, cy - 5, max(10, bw * frac), 10, 5)
            rgba(ctx, BLUE, a)
            ctx.fill()
        inc = int(round(n * (0.30 + 0.02 * ((i * 7) % 5))))
        text(ctx, f"include {inc}  ·  exclude {n - inc}", x0 + w0, cy - 13, 20, FONT_SANS, MUTED, a, "right")

    # Right: three short statements
    x = 1300
    for i, (title, sub, phrase, shift, col) in enumerate(AGENT_POINTS):
        k = rise(t, c("agent", phrase, shift), 0.5)
        y = 262 + i * 236
        hrule(ctx, x, y, 46 * k, col, k, 3)
        text(ctx, title, x, y + 26 + 8 * (1 - k), 38, FONT_BOLD, INK, k)
        text(ctx, sub, x, y + 86 + 8 * (1 - k), 24, FONT_SANS, MUTED, k, width=500, spacing=1.25)


# --------------------------------------------------------------------------- #
# 6. Continuous 5-step walkthrough, as a screen recording of one session
# --------------------------------------------------------------------------- #

RAIL = ["Describe", "Plan", "Register", "Pilot", "Run"]
WX, WY, WW, WH = 120, 196, 1680, 820          # the app window
SB = 300                                       # its sidebar
MX, MW = WX + SB, WW - SB                      # main pane
CX, CW = MX + 70, MW - 140                     # chat column
CY0, CY1 = WY + TOP + 62, WY + WH - 108        # chat region, top and bottom
IN_Y = WY + WH - 90                            # input box
SEND = (CX + CW - 30, IN_Y + 31)
BX, BY, BW = 460, 176, 1340                    # the browser that opens over the app
BUBBLE_H = 56
Y_Q, Y_B, Y_C, Y_D = 138, 540, 1086, 1280    # transcript y of the questions, register, pilot, run
SCROLL = [0, 0, Y_B, Y_B + 186, Y_C + 54]       # how far it has scrolled in each step

PROMPT = "I want to run a meta-analysis on emotion regulation"
REGISTER, RUN = "Looks good. Register it.", "Looks right. Run the full review."
QUESTIONS = [
    ("Where should the studies come from?", ["NeuroStore", "PubMed"], [0], "where to search"),
    ("Which populations should be included?", ["Healthy only", "Clinical only", "Healthy and clinical"], [2],
     "which populations"),
    ("Which meta-analyses should it produce?", ["Down-regulation", "Up-regulation", "Maintain"], [0, 1, 2],
     "which meta-analyses"),
]
CRITERIA = [
    ("Meta-analyses", "", "down_regulation  ·  up_regulation  ·  maintain"),
    ("Inclusion", "I1–I4", "Human task fMRI, instructed regulation or maintain, whole-brain coordinates"),
    ("Exclusion", "E1–E4", "ROI-only results, reviews, empathy tasks, non-fMRI modalities"),
]
PILOT_MSG, RUN_MSG = "Pilot finished. Check the judges' decisions on the", "Done: 153 studies, 3 maps. Open the"


def rail(ctx, t, active, t_on, y=100):
    x0, x1 = 260, 1520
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
        text(ctx, name, xs[i], y + 32, 21, FONT_BOLD if cur else FONT_MED, INK if done or cur else DIM,
             1, "center")


def chat_input(ctx, s, a, live, hint):
    x, y, w, h = CX, IN_Y, CW, 62
    rrect(ctx, x, y, w, h, 12)
    rgba(ctx, WHITE, a)
    ctx.fill_preserve()
    rgba(ctx, BLUE if live else LINE, a)
    ctx.set_line_width(2.0 if live else 1.5)
    ctx.stroke()
    text(ctx, esc(s) if s else hint, x + 22, y + 16, 23, FONT_SANS, INK if s else DIM, a)
    rrect(ctx, x + w - 52, y + 9, 44, 44, 9)
    rgba(ctx, BLUE, a)
    ctx.fill()
    arrow(ctx, SEND[0], y + 42, SEND[0], y + 21, WHITE, a, 2.8, 9)


def bubble(ctx, s, y, a):
    """The user's message, right-aligned in the chat column."""
    if a <= 0:
        return
    w, _ = text_size(ctx, esc(s), 23, FONT_SANS)
    x = CX + CW - w - 44
    rrect(ctx, x, y, w + 44, BUBBLE_H, 14)
    rgba(ctx, TINT, a)
    ctx.fill()
    text(ctx, esc(s), x + 22, y + 13, 23, FONT_SANS, INK, a)


def link(ctx, s, x, y, a):
    w, _ = text(ctx, s, x, y, 23, FONT_MED, CERULEAN, a)
    hrule(ctx, x, y + 31, w, CERULEAN, 0.8 * a, 1.6)
    return w


def option_boxes(ctx):
    """Screen rectangles of the answer buttons on the planning page: [question][option] -> (x, y, w, h)."""
    out, y = [], CY0 + 24 + Y_Q
    for _, opts, _, _ in QUESTIONS:
        ox, row = CX + 38, []
        for opt in opts:
            bw = text_size(ctx, opt, 21, FONT_MED)[0] + 68
            row.append((ox, y + 44, bw, 46))
            ox += bw + 14
        out.append(row)
        y += 122
    return out


def sidebar(ctx, t, a, files):
    x, y = WX + 24, WY + TOP + 26
    text(ctx, "<span letter_spacing='1500'>SESSIONS</span>", x, y, 14, FONT_BOLD, DIM, a)
    y += 32
    rrect(ctx, WX + 12, y - 5, SB - 24, 42, 8)
    rgba(ctx, TINT, a)
    ctx.fill()
    text(ctx, "Emotion regulation", x + 8, y + 2, 20, FONT_MED, INK, a)
    text(ctx, "Motor imagery", x + 8, y + 50, 20, FONT_SANS, MUTED, a)
    y += 116
    text(ctx, "<span letter_spacing='1500'>WORKSPACE</span>", x, y, 14, FONT_BOLD, DIM, a)
    y += 32
    text(ctx, "emotion_regulation/", x + 8, y, 18, FONT_MONO, INK, a)
    y += 38
    for label, t_on, col, _ in files:
        k = rise(t, t_on, 0.3)
        if k <= 0:
            continue
        flash = fall(t, t_on + 0.6, 1.0)
        rrect(ctx, WX + 12, y - 6, SB - 24, 36, 6)
        rgba(ctx, col, 0.16 * flash * a)
        ctx.fill()
        text(ctx, label, x + 30, y, 17, FONT_MONO, col if col == ORANGE else mix(MUTED, col, flash), a * k)
        y += 38
    hrule(ctx, WX + 16, WY + WH - 64, SB - 32, LINE, a, 1.2)
    text(ctx, "Skill", x, WY + WH - 44, 18, FONT_SANS, MUTED, a)
    text(ctx, "cbma-review", WX + SB - 24, WY + WH - 43, 17, FONT_MONO, INK, a, "right")


def s_walk(ctx, t):
    light_page(ctx, progress=_PROGRESS)
    starts = [0.0, c("plan", None, -0.25), c("protocol", None, -0.25),
              c("pilot", None, -0.25), c("run", None, -0.25)]
    active = max(i for i, s in enumerate(starts) if t >= s)
    rail(ctx, t, active, starts[active])
    nxt = starts[active + 1] if active + 1 < len(starts) else 1e9
    a = min(rise(t, starts[active] + 0.04, 0.35), fall(t, nxt - 0.25, 0.25))
    top0 = CY0 + 24
    win = rise(t, 0.12, 0.5)

    # One transcript; it scrolls up as the session goes on
    scroll = 0.0
    for when, target in zip(starts[:4] + [starts[4] + 1.95], SCROLL):
        scroll = lerp(scroll, target, ease((t - when + 0.1) / 0.6))

    def sy(y):
        return top0 + y - scroll

    # When things happen
    t_type, send = c("chat", "describe"), c("plan", None, -0.45)
    q_on = [c("plan", ph, -0.3) for _, _, _, ph in QUESTIONS]
    picks = {(0, 0): c("plan", "where to search", 0.5), (1, 2): c("plan", "which populations", 0.75),
             (2, 0): c("plan", "which meta-analyses", 0.55), (2, 1): c("plan", "which meta-analyses", 0.95),
             (2, 2): c("plan", "which meta-analyses", 1.35)}
    reg_type, reg_send = c("protocol", "locked into", -1.15), c("protocol", "locked into", -0.3)
    t_reg = c("protocol", "registered protocol")
    t_link = c("pilot", "A review page", -0.4)
    t_ev, t_assess = c("pilot", "beside its evidence", -0.2), c("pilot", "assess", -0.1)
    t_agree, t_amend = t_assess + 1.0, c("pilot", "amend the protocol", -0.2)
    run_type, run_send = starts[4] + 1.0, starts[4] + 2.05
    t_res = c("run", "building your maps", -0.5)

    # Where the pointer goes: every stop is a click
    boxes = option_boxes(ctx)
    bh = BW * 1425 / 2400
    zw = 760
    zh, zx, zy = 86 * zw / 664, BX + BW - zw - 44, BY + 40 + bh - 86 * zw / 664 - 46
    link3 = (CX + text_size(ctx, PILOT_MSG, 23, FONT_SANS)[0] + 70, top0 + Y_C + 138 - SCROLL[3] + 18)
    link4 = (CX + text_size(ctx, RUN_MSG, 23, FONT_SANS)[0] + 70, top0 + Y_D + 360 - SCROLL[4] + 18)
    rest = (SEND[0] - 190, SEND[1] - 110)
    stops = [(send - 0.06, SEND, 0.7, True)]             # (arrives, where, seconds of travel, clicks)
    for (qi, oi), tp in sorted(picks.items(), key=lambda kv: kv[1]):
        x, y, w, h = boxes[qi][oi]
        stops.append((tp, (x + w * 0.5, y + h * 0.6), 0.5 if oi == QUESTIONS[qi][2][0] else 0.3, True))
    stops += [(reg_send - 0.06, SEND, 0.7, True), (reg_send + 0.9, rest, 0.6, False),
              (t_link, link3, 0.6, True), (t_agree, (zx + zw * 0.36, zy + zh * 0.55), 0.8, True),
              (run_send - 0.06, SEND, 0.7, True), (run_send + 0.9, rest, 0.6, False),
              (t_res, link4, 0.6, True), (t_res + 1.3, (BX + BW - 150, BY + 560), 0.9, False)]

    files = [("review.yaml", picks[(2, 2)] + 0.35, BLUE, ""), ("ledger.sqlite", starts[2] + 0.9, BLUE, ""),
             ("protocol/v001.json", t_reg, GREEN, ""), ("pilot/", starts[3] + 0.8, BLUE, ""),
             ("protocol/v002.json", t_amend, ORANGE, ""), ("results/", t_res - 0.6, BLUE, "")]
    status = ["New review", "Draft protocol", "Protocol v1 registered" if t >= t_reg else "Draft protocol",
              "Pilot  ·  40 abstracts, 8 records", "Full run  ·  1,847 studies"][active]

    # The app
    app_window(ctx, WX, WY, WW, WH, win, "Claude Code  —  emotion_regulation", SB)
    sidebar(ctx, t, win, files)
    hw, _ = text(ctx, "Emotion regulation", MX + 44, WY + TOP + 16, 24, FONT_BOLD, INK, win)
    text(ctx, "./emotion_regulation", MX + 44 + hw + 18, WY + TOP + 21, 18, FONT_MONO, MUTED, win)
    text(ctx, status, MX + MW - 40, WY + TOP + 20, 19, FONT_SANS, MUTED, win, "right")
    hrule(ctx, MX, WY + TOP + 62, MW, LINE, win, 1.2)

    s_in, live = "", False
    if active == 0 and t < send:
        s_in, live = typed(PROMPT, t, t_type, 30) + (caret(t) if t > t_type else ""), t > t_type
    elif active == 2 and reg_type <= t < reg_send:
        s_in, live = typed(REGISTER, t, reg_type, 34) + caret(t), True
    elif active == 4 and run_type <= t < run_send:
        s_in, live = typed(RUN, t, run_type, 40) + caret(t), True
    chat_input(ctx, s_in, win, live, "Describe a review…" if active == 0 else "Reply…")

    ctx.save()
    ctx.rectangle(MX + 2, CY0 + 2, MW - 4, CY1 - CY0)
    ctx.clip()
    hint = win * fall(t, send - 0.1, 0.25)
    synth_icon(ctx, MX + MW / 2, CY0 + 200, 92, 0.95 * hint)
    text(ctx, tight("What would you like to review?", -600), MX + MW / 2, CY0 + 276, 36, FONT_SERIF, MUTED,
         hint, "center")

    # Describe, plan
    k = rise(t, send, 0.25)
    bubble(ctx, PROMPT, sy(0) + 10 * (1 - k), k)
    text(ctx, "I'll set up the review in <span font_family='Roboto Mono'>./emotion_regulation</span>. "
              "A few questions first:", CX, sy(Y_Q - 58), 23, FONT_SANS, INK, rise(t, starts[1] + 0.3, 0.4))
    for qi, (q, opts, _, _) in enumerate(QUESTIONS):
        k, y = rise(t, q_on[qi], 0.4), sy(Y_Q + qi * 122)
        text(ctx, f"{qi + 1}.", CX, y, 24, FONT_BOLD, BLUE, k)
        text(ctx, q, CX + 38, y, 24, FONT_MED, INK, k)
        for oi, opt in enumerate(opts):
            x, _, w, h = boxes[qi][oi]
            by = y + 44
            sel = rise(t, picks[(qi, oi)], 0.18) if (qi, oi) in picks else 0.0
            if k <= 0:
                continue
            rrect(ctx, x, by, w, h, 8)
            rgba(ctx, mix(WHITE, BLUE, sel), k)
            ctx.fill_preserve()
            rgba(ctx, mix(LINE, BLUE, sel), k)
            ctx.set_line_width(1.5)
            ctx.stroke()
            rgba(ctx, DIM, k * (1 - sel))
            ctx.set_line_width(1.8)
            ctx.arc(x + 24, by + h / 2, 8.5, 0, 2 * math.pi)
            ctx.stroke()
            check(ctx, x + 24, by + h / 2, 14, WHITE, k * sel, 3.0)
            text(ctx, opt, x + 46, by + 9, 21, FONT_MED, mix(INK, WHITE, sel), k)

    # Register
    s2 = starts[2]
    for i, (name, result) in enumerate((("review.yaml", "Drafted criteria and 3 meta-analyses"),
                                        ("neurostore.py search", "1,847 coordinate studies found"),
                                        ("ledger.py check", "Criteria and query verified"))):
        tool_row(ctx, CX, sy(Y_B + i * 58), CW, name, result if t >= s2 + 0.75 + i * 0.35 else "",
                 rise(t, s2 + 0.35 + i * 0.3, 0.3), t, s2 + 0.75 + i * 0.35)
    k, y = rise(t, c("protocol", "numbered criteria", -0.3), 0.45), sy(Y_B + 186)
    if k > 0:
        rrect(ctx, CX, y, CW, 170, 8)
        rgba(ctx, ROW_BG, k)
        ctx.fill_preserve()
        rgba(ctx, LINE, k)
        ctx.set_line_width(1.2)
        ctx.stroke()
        rgba(ctx, BLUE, k)
        ctx.rectangle(CX, y + 1, 5, 168)
        ctx.fill()
    for i, (name, code, body) in enumerate(CRITERIA):
        ry = y + 22 + i * 46
        text(ctx, name, CX + 32, ry, 21, FONT_BOLD, INK, k)
        if code:
            text(ctx, code, CX + 210, ry + 2, 18, FONT_MONO, CERULEAN, k)
        text(ctx, body, CX + (300 if code else 210), ry + (0 if code else 2), 21 if code else 19,
             FONT_SANS if code else FONT_MONO, MUTED if code else CERULEAN, k)
    k = rise(t, reg_send, 0.25)
    bubble(ctx, REGISTER, sy(Y_B + 374) + 10 * (1 - k), k)
    r, by = rise(t, t_reg, 0.4), sy(Y_B + 446)
    card(ctx, CX, by, CW, 76, r, r=8, fill=rgb("#edf7f1"), border=GREEN, lift=False)
    lock(ctx, CX + 44, by + 36, 38, GREEN, r)
    text(ctx, "Protocol v1 registered", CX + 84, by + 21, 26, FONT_BOLD, GREEN, r)
    text(ctx, "Locked before any paper is screened", CX + CW - 28, by + 25, 20, FONT_SANS, MUTED, r, "right")

    # Pilot
    s3 = starts[3]
    n40, n8 = clamp((t - s3 - 0.7) / 1.9), clamp((t - s3 - 1.4) / 1.9)
    tool_row(ctx, CX, sy(Y_C), CW, "Pilot  ·  abstracts", f"{int(round(40 * n40))} of 40 judged",
             rise(t, s3 + 0.5, 0.3), t, s3 + 2.6, bar=n40, mono=False)
    tool_row(ctx, CX, sy(Y_C + 60), CW, "Pilot  ·  full records", f"{int(round(8 * n8))} of 8 judged",
             rise(t, s3 + 1.2, 0.3), t, s3 + 3.3, bar=n8, mono=False)
    k = rise(t, t_link - 0.9, 0.35)
    w, _ = text(ctx, PILOT_MSG, CX, sy(Y_C + 138), 23, FONT_SANS, INK, k)
    link(ctx, "review page", CX + w + 8, sy(Y_C + 138), k)

    # Run
    k = rise(t, run_send, 0.25)
    bubble(ctx, RUN, sy(Y_D) + 10 * (1 - k), k)
    stages = [("Abstract screening", c("run", "full review", 0.1), 1.3,
               lambda p: f"1,847  →  {int(round(628 * p)):,} passed"),
              ("Record screening", c("run", "screening papers", 0.3), 1.3,
               lambda p: f"628  →  {int(round(153 * p))} included"),
              ("Analysis selection", c("run", "reported contrasts", -0.2), 1.3,
               lambda p: f"{int(round(299 * p))} analyses selected"),
              ("Meta-analysis", c("run", "reported contrasts", 1.2), 0.9,
               lambda p: f"{int(round(3 * p))} of 3 maps")]
    for i, (name, t0, dur, fmt) in enumerate(stages):
        pr = clamp((t - t0) / dur)
        tool_row(ctx, CX, sy(Y_D + 78 + i * 66), CW, name, fmt(ease(pr)), rise(t, t0 - 0.25, 0.3), t, t0 + dur,
                 h=54, bar=pr, mono=False)
    k = rise(t, t_res - 0.6, 0.3)
    w, _ = text(ctx, RUN_MSG, CX, sy(Y_D + 360), 23, FONT_SANS, INK, k)
    link(ctx, "results page", CX + w + 8, sy(Y_D + 360), k)
    ctx.restore()

    # The browser that opens over the app: review page, then results
    if active == 3:
        b = a * rise(t, t_link + 0.1, 0.45)
        if b > 0:
            _, to = browser(ctx, "docs_review-page-decision.png", BX, BY + 14 * (1 - b), BW,
                            "localhost  ·  review page", b)
            ev = b * rise(t, t_ev, 0.45) * fall(t, t_assess - 0.05, 0.35)
            x0, y0 = to(832, 622)
            x1, y1 = to(2118, 1250)
            rrect(ctx, x0, y0, x1 - x0, y1 - y0, 8)
            rgba(ctx, ORANGE, ev)
            ctx.set_line_width(4.5)
            ctx.stroke()
            z = b * rise(t, t_assess, 0.45)
            if z > 0:
                dy = 12 * (1 - z)
                shadow(ctx, zx - 14, zy - 14 + dy, zw + 28, zh + 28, 12, z, 1.5)
                rrect(ctx, zx - 14, zy - 14 + dy, zw + 28, zh + 28, 12)
                rgba(ctx, WHITE, z)
                ctx.fill_preserve()
                rgba(ctx, ORANGE, z)
                ctx.set_line_width(3.5)
                ctx.stroke()
                paste(ctx, "docs_review-page-decision.png", zx, zy + dy, zw, z, crop=(1508, 1336, 664, 86))
    elif active == 4:
        b = a * rise(t, t_res + 0.1, 0.5)
        if b > 0:
            browser(ctx, "docs_results-overlay.png", BX, BY + 14 * (1 - b), BW, "localhost  ·  results", b)

    # The pointer, and a ring wherever it clicks
    px, py = pointer_at(t, [(0.0, CX + CW - 260, IN_Y - 170, 0.6)] + [(ts, x, y, tr) for ts, (x, y), tr, _ in stops])
    for ts, (x, y), _, clicks in stops:
        if clicks:
            click(ctx, t, ts, x, y)
    pointer(ctx, px, py, win)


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
# 9. Finale: Try it now. (the install, typed in a terminal)
# --------------------------------------------------------------------------- #

TERM = [
    ("/plugin marketplace add neurostuff/synthesizer", "Marketplace added"),
    ("/plugin install synthesizer@synthesizer", "Synthesizer installed"),
    ("Plan a meta-analysis of emotion regulation", None),
]
CPS = 38
CORAL = rgb("#d97757")


def s_cta(ctx, t):
    dark_page(ctx, band=170, progress=_PROGRESS)
    k = rise(t, 0.10, 0.5)
    text(ctx, tight("Try it now.", -1400), 120, 86 + 10 * (1 - k), 86, FONT_SERIF, WHITE, k)

    # Left: Claude Code in a terminal
    a = rise(t, 0.30, 0.6)
    x, y, w, h = 120, 226, 1100, 584
    rrect(ctx, x, y, w, h, 12)
    rgba(ctx, rgb("#06101c"), a)
    ctx.fill_preserve()
    rgba(ctx, WHITE, 0.16 * a)
    ctx.set_line_width(1.5)
    ctx.stroke()
    for i, col in enumerate(LIGHTS):
        rgba(ctx, col, 0.9 * a)
        ctx.arc(x + 28 + i * 22, y + 25, 6.5, 0, 2 * math.pi)
        ctx.fill()
    text(ctx, "claude  —  ~/emotion_regulation", x + w / 2, y + 13, 18, FONT_MED, rgb("#8ba3ba"), a, "center")
    hrule(ctx, x + 1, y + 50, w - 2, WHITE, 0.08 * a, 1.0)
    text(ctx, "✻", x + 38, y + 74, 28, FONT_MONO, CORAL, a)
    text(ctx, "Welcome to Claude Code", x + 78, y + 76, 26, FONT_MONO, WHITE, a)
    text(ctx, "cwd: ~/emotion_regulation", x + 78, y + 116, 21, FONT_MONO, rgb("#8ba3ba"), a)

    starts = [c("cta", "add the plugin", -0.35)]
    starts.append(starts[0] + len(TERM[0][0]) / CPS + 0.65)
    starts.append(max(c("cta", "describe your first"), starts[1] + len(TERM[1][0]) / CPS + 0.65))
    ly = y + 190
    for i, (cmd, done) in enumerate(TERM):
        if t < starts[i]:
            if i == 0:
                text(ctx, "&gt;", x + 38, ly, 28, FONT_MONO, ORANGE_L, a)
                text(ctx, caret(t), x + 78, ly, 28, FONT_MONO, WHITE, a)
            break
        s = typed(cmd, t, starts[i], CPS)
        end = starts[i] + len(cmd) / CPS
        live = t < end + (0.28 if done else 1e9)
        text(ctx, "&gt;", x + 38, ly, 28, FONT_MONO, ORANGE_L, a)
        text(ctx, esc(s) + (caret(t) if live else ""), x + 78, ly, 28, FONT_MONO, WHITE, a)
        ly += 56
        if done:
            d = rise(t, end + 0.22, 0.25)
            check(ctx, x + 90, ly + 17, 18, rgb("#6fd08c"), a * d, 3.6)
            text(ctx, done, x + 118, ly, 25, FONT_MONO, rgb("#6fd08c"), a * d)
            ly += 74

    text(ctx, "Also works in Codex, Gemini CLI, Cursor, and Antigravity.", 124, 836, 24, FONT_SANS, WHITE, 0.78 * a)

    # Right: the mark, the name, the address
    r = rise(t, 0.45, 0.7)
    cx = 1545
    family_icon(ctx, "synthesizer", cx, 380 + 10 * (1 - r), 210, r, ring=mix(BLUE_L, WHITE, 0.25))
    text(ctx, tight("Synthesizer", -1100), cx, 516, 62, FONT_SERIF, WHITE, r, "center")
    text(ctx, "Free and open source", cx, 606, 26, FONT_SANS, WHITE, 0.78 * r, "center")
    u = rise(t, c("cta", "free and open source", 0.2), 0.5)
    label = "neurostuff.github.io/synthesizer"
    tw, _ = text_size(ctx, label, 28, FONT_MED)
    text(ctx, label, cx, 682, 28, FONT_MED, mix(BLUE_L, WHITE, 0.35), u, "center")
    hrule(ctx, cx - tw / 2, 722, tw, BLUE_L, 0.65 * u, 2.0)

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
    ("walk", s_walk, ["chat", "plan", "protocol", "pilot", "run"], 0.6, 1.7, 0.55),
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
