"""Synthesizer intro video, in Neurosynth Compose's look (1080p, 30 fps, narrated).

    python3 reports/synthesizer_video/make_video.py                    # renders synthesizer_intro.mp4
    python3 reports/synthesizer_video/make_video.py --still 52.0       # one frame, by time
    python3 reports/synthesizer_video/make_video.py --at example:9     # one frame, 9 s into a scene
    python3 reports/synthesizer_video/make_video.py --schedule         # scene and narration times

Scenes are timed to the narration (narration.py writes audio/clips.json with each line's length
and when each character is spoken), so things come on screen as they are named. Without clips
the lengths are estimated from the text and the video renders silent.
Assets: prepare_assets.py, render_brains.py, capture_sites.py. Every number on screen is listed
in NUMBERS.md with its source.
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

from kit import (ASSETS, AUDIO, BLUE, BLUE_L, CLIPS, DIM, FPS, GREEN, GREY, H, HERE, INK, LINE, MUTED, NAVY,
                 ORANGE, ORANGE_L, PAPER, RED, TINT, W, WHITE, arrow, badge, blue_page, brain, browser, card,
                 check, chip, clamp, cross, ease, esc, fall, footer, heading, lerp, light_page, lock, mix,
                 paste, pill, rgb, rgba, rise, rrect, said, shadow, spaced, speech, text, text_size, wordmark)

ST = {}                          # narration key -> seconds into its scene at which the line starts


def c(key, phrase=None, shift=0.0):
    """Seconds into the scene at which `phrase` of line `key` is spoken (or the line starts)."""
    return ST[key] + (said(key, phrase) if phrase else 0.0) + shift


def rnd(i, k=0):
    return (math.sin(i * 12.9898 + k * 78.233) * 43758.5453) % 1


def typed(s, t, t0, cps=26):
    """The part of s typed by time t, starting at t0."""
    return s[:int(clamp((t - t0) * cps, 0, len(s)))]


def caret(t):
    return "▍" if (t * 2) % 2 < 1.2 else " "


# --------------------------------------------------------------------------- #
# Small drawings
# --------------------------------------------------------------------------- #

def glyph(ctx, kind, cx, cy, s, color, a=1.0):
    """Line icons about 2*s across."""
    if a <= 0:
        return
    ctx.save()
    rgba(ctx, color, a)
    ctx.set_line_width(max(2.5, s * 0.15))
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    if kind == "search":
        ctx.arc(cx - s * 0.18, cy - s * 0.18, s * 0.58, 0, 2 * math.pi)
        ctx.stroke()
        ctx.move_to(cx + s * 0.28, cy + s * 0.28)
        ctx.line_to(cx + s * 0.85, cy + s * 0.85)
        ctx.stroke()
    elif kind == "screen":
        ctx.move_to(cx - s * 0.9, cy - s * 0.7)
        ctx.line_to(cx + s * 0.9, cy - s * 0.7)
        ctx.line_to(cx + s * 0.22, cy + s * 0.1)
        ctx.line_to(cx + s * 0.22, cy + s * 0.8)
        ctx.line_to(cx - s * 0.22, cy + s * 0.55)
        ctx.line_to(cx - s * 0.22, cy + s * 0.1)
        ctx.close_path()
        ctx.stroke()
    elif kind == "extract":
        rrect(ctx, cx - s * 0.9, cy - s * 0.7, s * 1.8, s * 1.4, s * 0.12)
        ctx.stroke()
        for v in (-0.22, 0.24):
            ctx.move_to(cx - s * 0.9, cy + s * v)
            ctx.line_to(cx + s * 0.9, cy + s * v)
        ctx.move_to(cx - s * 0.25, cy - s * 0.7)
        ctx.line_to(cx - s * 0.25, cy + s * 0.7)
        ctx.stroke()
    elif kind == "analyse":
        for r in (0.85, 0.5):
            ctx.arc(cx, cy, s * r, 0, 2 * math.pi)
            ctx.stroke()
        ctx.arc(cx, cy, s * 0.17, 0, 2 * math.pi)
        ctx.fill()
    elif kind == "person":
        ctx.arc(cx, cy - s * 0.42, s * 0.36, 0, 2 * math.pi)
        ctx.stroke()
        ctx.arc(cx, cy + s * 0.95, s * 0.78, math.pi * 1.12, math.pi * 1.88)
        ctx.stroke()
    elif kind == "doc":
        ctx.move_to(cx - s * 0.6, cy - s * 0.85)
        ctx.line_to(cx + s * 0.25, cy - s * 0.85)
        ctx.line_to(cx + s * 0.6, cy - s * 0.5)
        ctx.line_to(cx + s * 0.6, cy + s * 0.85)
        ctx.line_to(cx - s * 0.6, cy + s * 0.85)
        ctx.close_path()
        ctx.stroke()
        for v in (-0.2, 0.15, 0.5):
            ctx.move_to(cx - s * 0.3, cy + s * v)
            ctx.line_to(cx + s * 0.3, cy + s * v)
        ctx.stroke()
    elif kind == "key":
        ctx.arc(cx - s * 0.45, cy, s * 0.36, 0, 2 * math.pi)
        ctx.stroke()
        ctx.move_to(cx - s * 0.09, cy)
        ctx.line_to(cx + s * 0.85, cy)
        ctx.move_to(cx + s * 0.5, cy)
        ctx.line_to(cx + s * 0.5, cy + s * 0.32)
        ctx.move_to(cx + s * 0.78, cy)
        ctx.line_to(cx + s * 0.78, cy + s * 0.26)
        ctx.stroke()
    elif kind == "plan":
        rrect(ctx, cx - s * 0.9, cy - s * 0.58, s * 1.8, s * 1.16, s * 0.16)
        ctx.stroke()
        ctx.move_to(cx - s * 0.9, cy - s * 0.18)
        ctx.line_to(cx + s * 0.9, cy - s * 0.18)
        ctx.move_to(cx - s * 0.55, cy + s * 0.26)
        ctx.line_to(cx - s * 0.1, cy + s * 0.26)
        ctx.stroke()
    ctx.restore()


def icon_disc(ctx, kind, cx, cy, r, a=1.0, color=BLUE, struck=False):
    if a <= 0:
        return
    rgba(ctx, TINT, a)
    ctx.arc(cx, cy, r, 0, 2 * math.pi)
    ctx.fill()
    glyph(ctx, kind, cx, cy, r * 0.56, color, a)
    if struck:
        ctx.save()
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        for col, lw in ((TINT, 0.22), (RED, 0.11)):      # a thin gap, then the strike
            rgba(ctx, col, a)
            ctx.set_line_width(r * lw)
            ctx.move_to(cx - r * 0.66, cy + r * 0.66)
            ctx.line_to(cx + r * 0.66, cy - r * 0.66)
            ctx.stroke()
        ctx.restore()


def family_icon(ctx, which, cx, cy, size, a=1.0, ring=None):
    """The three members' marks, centred on (cx, cy). `ring` outlines the two round logos, for
    grounds they would otherwise melt into."""
    x, y = cx - size / 2, cy - size / 2
    if which == "synthesizer":
        shadow(ctx, x, y, size, size, size * 0.22, a * 0.8)
        paste(ctx, "icon_synthesizer.png", x, y, size, a, radius=size * 0.22)
        return
    paste(ctx, "logo_neurosynth.png" if which == "neurosynth" else "logo_compose.png", x, y, size, a)
    if ring and a > 0:
        rgba(ctx, ring, a)
        ctx.set_line_width(max(2, size * 0.03))
        ctx.arc(cx, cy, size / 2 - 0.5, 0, 2 * math.pi)
        ctx.stroke()


def family_row(ctx, cy, alphas, size=88, subs=True, gap=96):
    """Neurosynth, Neurosynth Compose and Synthesizer in a centred row on the navy band."""
    ns, ss = size * 0.39 if subs else size * 0.43, size * 0.26
    widths = []
    for which, name, what in FAMILY:
        nw = text_size(ctx, name, ns, "Roboto Medium")[0] + (74 if subs and which == "synthesizer" else 0)
        widths.append(size * 1.27 + max(nw, text_size(ctx, what, ss, "Roboto")[0] if subs else 0))
    x = (W - sum(widths) - gap * (len(widths) - 1)) / 2
    for i, ((which, name, what), w) in enumerate(zip(FAMILY, widths)):
        k = alphas[i]
        family_icon(ctx, which, x + size / 2, cy, size, k, ring=WHITE if which == "neurosynth" else None)
        tx = x + size * 1.27
        if subs:
            nw, _ = text(ctx, name, tx, cy - size * 0.47, ns, "Roboto Medium", WHITE, k)
            text(ctx, what, tx, cy + size * 0.06, ss, "Roboto", WHITE, 0.78 * k)
            if which == "synthesizer":
                chip(ctx, tx + nw + 14, cy - size * 0.44, "NEW", ORANGE, k, 18, 12, 32, solid=True)
            if i < len(widths) - 1:
                arrow(ctx, x + w + gap * 0.28, cy, x + w + gap * 0.72, cy, WHITE, 0.45 * k, 3, 12)
        else:
            _, th = text_size(ctx, name, ns, "Roboto Medium")
            text(ctx, name, tx, cy - th / 2, ns, "Roboto Medium", WHITE, k)
        x += w + gap


# --------------------------------------------------------------------------- #
# 1. Title
# --------------------------------------------------------------------------- #

FAMILY = [("neurosynth", "Neurosynth", "Automated meta-analysis"),
          ("compose", "Neurosynth Compose", "Manual meta-analysis, streamlined"),
          ("synthesizer", "Synthesizer", "Agentic meta-analysis")]


def s_title(ctx, t):
    blue_page(ctx, band=250)
    p = rise(t, 0.15, 1.0)
    px = lerp(W + 40, 1150, p)
    rrect(ctx, px, 150, 1200, 540, 270)
    rgba(ctx, WHITE)
    ctx.fill()
    brain(ctx, "synthesizer_down_regulation_lateral", px + 150, 195, 610, rise(t, 0.5, 0.8))
    q = rise(t, 0.35, 0.8)
    wordmark(ctx, 120, 235 + 18 * (1 - q), 124, q)
    r = rise(t, c("title", "Meet", 0.5), 0.8)
    text(ctx, "Evidence synthesis for neuroimaging,\nrun by your own agent.", 124, 420 + 12 * (1 - r), 48,
         "Roboto Light", WHITE, r, spacing=1.18)
    f = rise(t, c("title", "The newest"), 0.7)
    rgba(ctx, ORANGE_L, f)
    ctx.rectangle(124, 607, 56 * f, 4)
    ctx.fill()
    text(ctx, spaced("PART OF THE NEUROSYNTH FAMILY"), 200, 593, 26, "Roboto Medium", ORANGE_L, f)
    family_row(ctx, H - 125, [rise(t, c("title", "Neurosynth family", -0.35) + i * 0.3, 0.6) for i in range(3)])


# --------------------------------------------------------------------------- #
# 2-5. The problem
# --------------------------------------------------------------------------- #

def mini_study(ctx, x, y, w, h, i, a, settle):
    """One study: a brain outline with a couple of real effects (orange) among noise (grey)."""
    if a <= 0:
        return
    card(ctx, x, y, w, h, a, r=10, lift=False)
    cx, cy, rx, ry = x + w / 2, y + h / 2, w * 0.37, h * 0.35
    ctx.save()
    ctx.translate(cx, cy)
    ctx.scale(rx, ry)
    ctx.arc(0, 0, 1, 0, 2 * math.pi)
    ctx.restore()
    rgba(ctx, TINT, a)
    ctx.fill_preserve()
    rgba(ctx, mix(LINE, DIM, 0.35), a)
    ctx.set_line_width(1.5)
    ctx.stroke()
    for k in range(3 + int(rnd(i, 5) * 3)):
        ux, uy = rnd(i, 30 + k) * 1.5 - 0.75, rnd(i, 50 + k) * 1.4 - 0.7
        if ux * ux + uy * uy < 0.72:
            rgba(ctx, GREY, a * lerp(0.75, 0.22, settle))
            ctx.arc(cx + ux * rx, cy + uy * ry, 4.2, 0, 2 * math.pi)
            ctx.fill()
    for k, (ux, uy) in enumerate(((-0.42, -0.22), (0.36, 0.24))):
        if rnd(i, k) < 0.8:
            jx, jy = (rnd(i, k + 10) - 0.5) * 0.24, (rnd(i, k + 20) - 0.5) * 0.24
            rgba(ctx, ORANGE, a)
            ctx.arc(cx + (ux + jx) * rx, cy + (uy + jy) * ry, 5.2 + 1.2 * settle, 0, 2 * math.pi)
            ctx.fill()


def s_why(ctx, t):
    light_page(ctx, "THE PROBLEM")
    heading(ctx, "No single study is definitive.", t)
    cw, ch, gap, x0, y0, rows = 158, 122, 18, 120, 262, 4
    settle = rise(t, c("why", "to show what holds up"), 1.0)
    for i in range(5 * rows):
        a = rise(t, 0.5 + i * 0.07, 0.5)
        mini_study(ctx, x0 + (i % 5) * (cw + gap), y0 + (i // 5) * (ch + gap), cw, ch, i, a, settle)
    cap = rise(t, c("why", "Samples are small"), 0.6)
    below = y0 + rows * (ch + gap) + 16
    text(ctx, "Each study: a small sample, a noisy result", x0, below, 31, "Roboto Light", MUTED, cap)
    m = rise(t, c("why", "Meta-analysis combines"), 0.8)
    arrow(ctx, 1015, 530, lerp(1015, 1130, m), 530, BLUE, m, 6, 24)
    chip(ctx, 1210, 262, "Meta-analysis", BLUE, m, 26, 24, 54, solid=True)
    brain(ctx, "reference_decrease_lateral", 1180, 336, 620, rise(t, c("why", "combines hundreds"), 0.9))
    text(ctx, "Hundreds of studies: what holds up", 1210, below, 31, "Roboto Light", MUTED, settle)


MANUAL_STEPS = [("search", "Search", "the literature", "You search"),
                ("screen", "Screen", "every paper", "screen every paper"),
                ("extract", "Extract", "every coordinate", "extract every"),
                ("analyse", "Analyse", "and report", "by hand")]


def s_manual(ctx, t):
    light_page(ctx, "THE PROBLEM")
    heading(ctx, "Done well, by hand, it is slow.", t)
    cw, gap = 390, 40
    for i, (kind, title, sub, phrase) in enumerate(MANUAL_STEPS):
        a = rise(t, c("manual", phrase), 0.5)
        x, y = 120 + i * (cw + gap), 260 + 14 * (1 - a)
        card(ctx, x, y, cw, 170, a)
        icon_disc(ctx, kind, x + 70, y + 85, 42, a)
        text(ctx, title, x + 134, y + 44, 36, "Roboto Medium", INK, a)
        text(ctx, sub, x + 134, y + 94, 24, "Roboto", MUTED, a)
        if i < 3:
            arrow(ctx, x + cw + 6, y + 85, x + cw + gap - 6, y + 85, DIM, a, 3, 11)
    t0 = c("manual", "more than a thousand")
    p = rise(t, t0, 0.5)
    hours = int(round(1000 * ease(clamp((t - t0) / 1.3))))
    text(ctx, f"{hours:,}+", 120, 520, 170, "Roboto Bold", BLUE, p)
    text(ctx, "hours of work", 128, 730, 40, "Roboto Light", INK, p)
    q = rise(t, c("manual", "over a year"), 0.6)
    text(ctx, "1 year+", 1000, 520, 170, "Roboto Bold", BLUE, q)
    text(ctx, "from start to finish", 1008, 730, 40, "Roboto Light", INK, q)
    footer(ctx, "Systematic reviews in medicine: Allen &amp; Olkin, JAMA 1999 (mean 1,139 hours); Borah et al., "
                "BMJ Open 2017 (mean 67 weeks).", p)


COMPOSE_POINTS = [("Search 82,000+ studies whose coordinates are already extracted", "a free platform"),
                  ("Curate, annotate and analyse, step by step", "guides you through"),
                  ("Free, open, and in your browser", "in your browser")]


def s_compose(ctx, t):
    light_page(ctx, "THE PROBLEM")
    heading(ctx, "Neurosynth Compose streamlines the manual route.", t)
    a = rise(t, 0.4, 0.6)
    paste(ctx, "logo_compose.png", 120, 258, 68, a)
    text(ctx, "neurosynth compose", 206, 266, 42, "Roboto Light", INK, a)
    y = 372
    for label, phrase in COMPOSE_POINTS:
        k = rise(t, c("compose", phrase), 0.5)
        badge(ctx, 142, y + 20, 19, GREEN, k)
        _, th = text(ctx, label, 182, y, 31, "Roboto", INK, k, width=600)
        y += th + 30
    v = rise(t, c("compose", "But a careful review"), 0.6)
    card(ctx, 120, 668 + 12 * (1 - v), 700, 150, v)
    rgba(ctx, ORANGE, v)
    rrect(ctx, 120, 668 + 12 * (1 - v), 10, 150, 5)
    ctx.fill()
    text(ctx, "Still a major commitment", 160, 692 + 12 * (1 - v), 36, "Roboto Medium", INK, v)
    text(ctx, "You screen and annotate every study yourself.", 160, 746 + 12 * (1 - v), 27, "Roboto", MUTED, v)
    b = rise(t, 0.5, 0.8)
    browser(ctx, "site_compose_home.png", 900, 250 + 16 * (1 - b), 900, "compose.neurosynth.org", b,
            crop=(72, 0, 2736, 1630))


AUTO_POINTS = [("Matches papers by keyword", "But it matches"),
               ("Can't apply your criteria", "It can't apply"),
               ("Pools every result in every paper", "And it pools")]


def s_auto(ctx, t):
    light_page(ctx, "THE PROBLEM")
    heading(ctx, "Automated meta-analysis is instant, but blunt.", t)
    b = rise(t, c("auto", "The original Neurosynth", -0.3), 0.8)
    browser(ctx, "site_neurosynth_term.png", 120, 250 + 16 * (1 - b), 800, "neurosynth.org", b,
            crop=(260, 116, 1760, 1400))
    paste(ctx, "logo_neurosynth.png", 1010, 262, 76, b)
    text(ctx, "Neurosynth", 1106, 262, 42, "Roboto Medium", INK, b)
    text(ctx, "Automated meta-analysis  ·  Yarkoni et al., 2011", 1106, 314, 24, "Roboto", MUTED, b)
    g = rise(t, c("auto", "gives you a map"), 0.5)
    card(ctx, 1010, 392, 790, 96, g)
    badge(ctx, 1062, 440, 21, GREEN, g)
    text(ctx, "A map for any term, in seconds", 1104, 420, 32, "Roboto", INK, g)
    for i, (label, phrase) in enumerate(AUTO_POINTS):
        k = rise(t, c("auto", phrase), 0.5)
        y = 520 + i * 118 + 12 * (1 - k)
        card(ctx, 1010, y, 790, 96, k)
        badge(ctx, 1062, y + 48, 21, RED, k, "cross")
        text(ctx, esc(label), 1104, y + 28, 32, "Roboto", INK, k)
    footer(ctx, "neurosynth.org, the term “emotion regulation”, captured 10 December 2026.", b)


# --------------------------------------------------------------------------- #
# 6. Introducing
# --------------------------------------------------------------------------- #

def s_intro(ctx, t):
    blue_page(ctx)
    k = rise(t, 0.2, 0.6)
    text(ctx, spaced("INTRODUCING"), 124, 300, 28, "Roboto Medium", ORANGE_L, k)
    p = rise(t, c("intro", "Synthesizer", -0.25), 0.8)
    text(ctx, "Synthesizer", 116, 338 + 18 * (1 - p), 160, "Roboto Medium", WHITE, p)
    q = rise(t, c("intro", "agentic"), 0.7)
    text(ctx, "Agentic, systematic meta-analysis\nfor neuroimaging.", 124, 560 + 12 * (1 - q), 52,
         "Roboto Light", WHITE, q, spacing=1.18)
    # Where it sits: rigor against speed.
    a = rise(t, 0.3, 0.8)
    x, y, w, h = 1040, 190, 760, 680
    shadow(ctx, x, y, w, h, 26, a, 2)
    rrect(ctx, x, y, w, h, 26)
    rgba(ctx, WHITE, a)
    ctx.fill()
    ox, oy, ex, ey = x + 96, y + h - 100, x + w - 56, y + 64
    arrow(ctx, ox, oy, ex, oy, DIM, a, 3, 14)
    arrow(ctx, ox, oy, ox, ey, DIM, a, 3, 14)
    text(ctx, "Speed", ex - 6, oy + 18, 26, "Roboto Medium", MUTED, a, "right")
    ctx.save()
    ctx.translate(ox - 52, ey + 6)
    ctx.rotate(-math.pi / 2)
    text(ctx, "Rigor", 0, 0, 26, "Roboto Medium", MUTED, a, "right")
    ctx.restore()
    for which, name, what, cx, cy, t0 in (
            ("compose", "Neurosynth Compose", "manual: rigorous, slow", ox + 150, ey + 110, 0.7),
            ("neurosynth", "Neurosynth", "automated: instant, blunt", ex - 150, oy - 150, 1.1)):
        k = rise(t, t0, 0.6)
        family_icon(ctx, which, cx, cy, 78, k, ring=LINE if which == "compose" else None)
        text(ctx, name, cx, cy + 50, 26, "Roboto Medium", INK, k, "center")
        text(ctx, what, cx, cy + 84, 21, "Roboto", MUTED, k, "center")
    s0 = c("intro", "Synthesizer")
    s = rise(t, s0, 0.7)
    cx, cy = ex - 150, ey + 110
    for j in range(2):
        ph = ((t - s0) * 0.55 + j * 0.5) % 1
        if t > s0:
            rgba(ctx, BLUE, 0.28 * (1 - ph) * s)
            ctx.set_line_width(3)
            ctx.arc(cx, cy, 58 + 46 * ph, 0, 2 * math.pi)
            ctx.stroke()
    family_icon(ctx, "synthesizer", cx, cy, 96 * (0.7 + 0.3 * s), s)
    text(ctx, "Synthesizer", cx, cy + 62, 30, "Roboto Bold", BLUE, s, "center")
    text(ctx, "agentic: rigorous, at scale", cx, cy + 100, 21, "Roboto", MUTED, s, "center")


# --------------------------------------------------------------------------- #
# 7. In your own agent
# --------------------------------------------------------------------------- #

AGENTS = [("Claude", "Claude"), ("Codex", "Codex"), ("Gemini", "Gemini"), ("Cursor", "and others"),
          ("Antigravity", "and others")]
AGENT_CARDS = [("doc", False, "Agents do the reading",
                "State-of-the-art AI agents screen every paper and judge every analysis against your criteria.",
                "state-of-the-art"),
               ("key", True, "No API keys", "Nothing to configure, and no separate bill.", "No API keys"),
               ("plan", True, "No new subscription", "The judges run on the plan you already have.",
                "No new subscription")]


def s_agent(ctx, t):
    light_page(ctx, "HOW IT WORKS")
    heading(ctx, "It runs in the coding agent you already use.", t)
    lab = rise(t, c("agent", "And it runs"), 0.5)
    text(ctx, "Works in", 120, 268, 28, "Roboto", MUTED, lab)
    x = 262
    for i, (name, phrase) in enumerate(AGENTS):
        k = rise(t, c("agent", phrase) + (0.25 if name == "Antigravity" else 0), 0.45)
        x += chip(ctx, x, 252 + 10 * (1 - k), name, BLUE, k, 30, 30, 64) + 20
    cw, gap = 530, 45
    for i, (kind, struck, title, body, phrase) in enumerate(AGENT_CARDS):
        k = rise(t, c("agent", phrase, -0.2 if i == 0 else 0), 0.6)
        cx, cy = 120 + i * (cw + gap), 410 + 16 * (1 - k)
        card(ctx, cx, cy, cw, 396, k)
        icon_disc(ctx, kind, cx + 96, cy + 100, 58, k, struck=struck)
        text(ctx, title, cx + 40, cy + 178, 40, "Roboto Medium", INK, k)
        text(ctx, body, cx + 40, cy + 244, 27, "Roboto", MUTED, k, width=cw - 80, spacing=1.12)
    footer(ctx, "Needs a coding agent that can launch subagents or headless sessions, not plain chat. Larger "
                "reviews usually need a paid plan.", rise(t, c("agent", "No API keys"), 0.6))


# --------------------------------------------------------------------------- #
# 8, 10. A review, step by step
# --------------------------------------------------------------------------- #

RAIL = ["Describe", "Plan", "Register", "Pilot", "Run"]
WALK = [("Describe your meta-analysis", "In plain language, in the agent you already use."),
        ("Plan it together", "A few questions: where to search, who to include, which maps to make."),
        ("Register the protocol", "Numbered criteria, locked before any paper is judged."),
        ("Pilot, then review", "A small random sample. Agree or disagree with each decision, then refine "
                               "the rules."),
        ("Run the full review", "Screening, analysis selection and maps. Every decision stays open to "
                                "inspection.")]
PX, PY, PW, PH = 800, 310, 1000, 660
PROMPT = "I want to run a meta-analysis on emotion regulation"
QUESTIONS = [("Where should the studies come from?", "NeuroStore", "where to search"),
             ("Which populations should be included?", "Healthy and clinical", "who to include"),
             ("Which meta-analyses should it produce?", "Down-regulation · Up-regulation · Maintain",
              "which maps")]
CRITERIA = [("Meta-analyses", "", "down_regulation · up_regulation · maintain"),
            ("Inclusion", "I1–I4", "Human task fMRI · instructed regulation or maintain · whole-brain "
                                  "coordinates"),
            ("Exclusion", "E1–E4", "ROI-only results · reviews · empathy tasks · non-fMRI modalities")]
FUNNEL = [("studies found in NeuroStore", 1847), ("passed abstract screening", 628), ("studies included", 153)]


def rail(ctx, t, active, t_on):
    """The five steps along the top. Step `active` is current; t_on is when it became so."""
    x0, x1, y = 330, 1590, 178
    xs = [lerp(x0, x1, i / (len(RAIL) - 1)) for i in range(len(RAIL))]
    rgba(ctx, LINE)
    ctx.set_line_width(4)
    ctx.move_to(x0, y)
    ctx.line_to(x1, y)
    ctx.stroke()
    k = rise(t, t_on, 0.6)
    reach = xs[active] if active == 0 else lerp(xs[active - 1], xs[active], k)
    rgba(ctx, BLUE)
    ctx.move_to(x0, y)
    ctx.line_to(reach, y)
    ctx.stroke()
    for i, name in enumerate(RAIL):
        done, cur = i < active, i == active
        r = 26 + (5 * k if cur else 0)
        ctx.arc(xs[i], y, r, 0, 2 * math.pi)
        rgba(ctx, BLUE if done or cur else WHITE)
        ctx.fill_preserve()
        rgba(ctx, BLUE if done or cur else LINE)
        ctx.set_line_width(3)
        ctx.stroke()
        if done:
            check(ctx, xs[i], y + 1, 22, WHITE, 1, 4.5)
        else:
            text(ctx, str(i + 1), xs[i], y - 17, 28, "Roboto Medium", WHITE if cur else DIM, 1, "center")
        text(ctx, name, xs[i], y + 42, 25, "Roboto Medium", INK if done or cur else DIM, 1, "center")


def walk_text(ctx, i, a, extra=None):
    title, body = WALK[i]
    _, th = text(ctx, title, 120, 360 + 14 * (1 - a), 46, "Roboto Medium", INK, a, width=650, spacing=1.08)
    _, bh = text(ctx, body, 120, 360 + th + 28, 30, "Roboto Light", MUTED, a, width=590, spacing=1.2)
    return 360 + th + 28 + bh


def chat_window(ctx, a):
    card(ctx, PX, PY, PW, PH, a, r=16)
    rgba(ctx, rgb("#f1f5f9"), a)
    rrect(ctx, PX + 1, PY + 1, PW - 2, 56, 15)
    ctx.fill()
    ctx.rectangle(PX + 1, PY + 30, PW - 2, 28)
    ctx.fill()
    for i in range(3):
        rgba(ctx, LINE, a)
        ctx.arc(PX + 30 + i * 24, PY + 29, 7, 0, 2 * math.pi)
        ctx.fill()
    text(ctx, "Your coding agent", PX + PW / 2, PY + 15, 21, "Roboto Medium", MUTED, a, "center")
    text(ctx, "./emotion_regulation", PX + PW - 28, PY + 16, 19, "Roboto Mono", DIM, a, "right")


def chat_input(ctx, s, a, live=True):
    x, y, w, h = PX + 28, PY + PH - 92, PW - 56, 64
    rrect(ctx, x, y, w, h, 14)
    rgba(ctx, WHITE, a)
    ctx.fill_preserve()
    rgba(ctx, BLUE if live else LINE, a)
    ctx.set_line_width(2)
    ctx.stroke()
    text(ctx, esc(s) if s else "Describe a review…", x + 24, y + 17, 25, "Roboto", INK if s else DIM, a)
    rgba(ctx, BLUE, a)
    rrect(ctx, x + w - 54, y + 10, 44, 44, 10)
    ctx.fill()
    arrow(ctx, x + w - 32, y + 44, x + w - 32, y + 22, WHITE, a, 3, 10)


def bubble(ctx, s, y, a, size=25):
    """A message from the user, right-aligned. Returns its height."""
    w, h = text_size(ctx, esc(s), size, "Roboto", PW - 220)
    x = PX + PW - 40 - w - 44
    rrect(ctx, x, y, w + 44, h + 28, 16)
    rgba(ctx, TINT, a)
    ctx.fill()
    text(ctx, esc(s), x + 22, y + 14, size, "Roboto", INK, a, width=PW - 220)
    return h + 28


def s_walk1(ctx, t):
    light_page(ctx, "HOW IT WORKS")
    starts = [0.0, c("plan", None, -0.3), c("protocol", None, -0.3), c("pilot", None, -0.3)]
    active = max(i for i, s in enumerate(starts) if t >= s)
    rail(ctx, t, active, starts[active])
    nxt = starts[active + 1] if active + 1 < len(starts) else 1e9
    a = min(rise(t, starts[active] + 0.05, 0.45), fall(t, nxt - 0.3, 0.3))
    walk_text(ctx, active, a)
    if active < 3:
        chat_window(ctx, 1.0 if active else rise(t, 0.2, 0.6))
    top = PY + 84
    send = c("plan", None, -0.55)
    if active == 0:
        s = typed(PROMPT, t, c("chat", "Just describe"), 24)
        done = t >= send
        chat_input(ctx, "" if done else s + (caret(t) if t > c("chat", "Just describe") else ""), rise(t, 0.2, 0.6),
                   not done)
        if done:
            bubble(ctx, PROMPT, top + 10 * (1 - rise(t, send, 0.3)), rise(t, send, 0.3))
    elif active == 1:
        bh = bubble(ctx, PROMPT, top, 1.0)
        chat_input(ctx, "", 1.0, False)
        y = top + bh + 22
        k0 = rise(t, starts[1] + 0.2, 0.5)
        text(ctx, "I'll set up the review in <span font_family='Roboto Mono'>./emotion_regulation</span>. "
                  "A few questions first:", PX + 40, y, 25, "Roboto", INK, a * k0)
        y += 54
        for i, (q, ans, phrase) in enumerate(QUESTIONS):
            k = a * rise(t, c("plan", phrase, -0.15), 0.45)
            rgba(ctx, BLUE, k)
            ctx.arc(PX + 58, y + 19, 17, 0, 2 * math.pi)
            ctx.fill()
            text(ctx, str(i + 1), PX + 58, y + 5, 22, "Roboto Medium", WHITE, k, "center")
            text(ctx, q, PX + 92, y + 3, 27, "Roboto Medium", INK, k)
            chip(ctx, PX + 92, y + 46, ans, BLUE, a * rise(t, c("plan", phrase, 0.45), 0.4), 23, 20, 46)
            y += 104
    elif active == 2:
        chat_input(ctx, "", 1.0, False)
        k0 = a * rise(t, starts[2] + 0.2, 0.5)
        x, y, w = PX + 40, top, PW - 80
        rrect(ctx, x, y, w, 262, 12)
        rgba(ctx, rgb("#f7fafc"), k0)
        ctx.fill_preserve()
        rgba(ctx, LINE, k0)
        ctx.set_line_width(1.5)
        ctx.stroke()
        rgba(ctx, BLUE, k0)
        rrect(ctx, x, y, 7, 262, 3)
        ctx.fill()
        for i, (name, code, body) in enumerate(CRITERIA):
            ry = y + 22 + i * 80
            text(ctx, name, x + 32, ry, 24, "Roboto Medium", INK, k0)
            if code:
                chip(ctx, x + 32, ry + 34, code, MUTED, k0, 18, 10, 30, font="Roboto Mono")
            text(ctx, body, x + 210, ry, 23, "Roboto Mono" if not code else "Roboto", MUTED if code else BLUE,
                 k0, width=w - 240, spacing=1.1)
        ok = c("protocol", "Once you confirm")
        bubble(ctx, "Looks good. Register it.", y + 280 + 10 * (1 - rise(t, ok, 0.3)), a * rise(t, ok, 0.3))
        r = a * rise(t, c("protocol", "registered"), 0.5)
        by = y + 360
        rrect(ctx, x, by, w, 86, 14)
        rgba(ctx, GREEN, 0.10 * r)
        ctx.fill_preserve()
        rgba(ctx, GREEN, r)
        ctx.set_line_width(2)
        ctx.stroke()
        lock(ctx, x + 52, by + 40, 46, GREEN, r)
        text(ctx, "Protocol v1 registered", x + 96, by + 14, 30, "Roboto Medium", GREEN, r)
        text(ctx, "The agent can no longer change the rules on its own.", x + 96, by + 52, 21, "Roboto", MUTED, r)
    else:
        b = a * rise(t, starts[3] + 0.1, 0.6)
        _, to = browser(ctx, "docs_review-page-decision.png", PX, PY, PW, "localhost  ·  review page", b)
        tag = a * rise(t, c("pilot", "on a small sample"), 0.5)
        chip(ctx, 120, 690, "Pilot: 40 abstracts · 8 study records", BLUE, tag, 25, 24, 56)
        ev = a * rise(t, c("pilot", "every decision"), 0.5) * fall(t, c("pilot", "You agree", -0.2), 0.4)
        x0, y0 = to(832, 622)
        x1, y1 = to(2118, 1250)
        rrect(ctx, x0, y0, x1 - x0, y1 - y0, 10)
        rgba(ctx, ORANGE, ev)
        ctx.set_line_width(5)
        ctx.stroke()
        chip(ctx, x0, y0 - 54, "The evidence behind each decision", ORANGE, ev, 22, 18, 44, solid=True)
        z = a * rise(t, c("pilot", "You agree"), 0.5)
        zw, zx, zy = 700, PX + PW - 730, PY + PH - 150 + 16 * (1 - z)
        shadow(ctx, zx - 14, zy - 14, zw + 28, 118, 16, z, 2)
        rrect(ctx, zx - 14, zy - 14, zw + 28, 118, 16)
        rgba(ctx, WHITE, z)
        ctx.fill_preserve()
        rgba(ctx, ORANGE, z)
        ctx.set_line_width(4)
        ctx.stroke()
        paste(ctx, "docs_review-page-decision.png", zx, zy, zw, z, crop=(1508, 1336, 664, 86))
    footer(ctx, "Illustrative session, following the emotion regulation example in the Synthesizer docs. "
                "The review page is a screenshot.", rise(t, 0.6, 0.6))


def s_walk2(ctx, t):
    light_page(ctx, "HOW IT WORKS")
    rail(ctx, t, 4, 0.1)
    a = rise(t, 0.15, 0.5)
    yb = walk_text(ctx, 4, a)
    chip(ctx, 120, yb + 44, "In a fraction of the time", BLUE, rise(t, c("run", "in a fraction"), 0.5), 26, 24,
         58, solid=True)
    swap = c("run", "builds your maps", -0.2)
    f = fall(t, swap, 0.4)
    text(ctx, "The emotion regulation example", PX, PY, 26, "Roboto Medium", MUTED, f * rise(t, 0.4, 0.5))
    t0s = [c("run", "screens the literature"), c("run", "screens the literature", 0.7),
           c("run", "selects the analyses")]
    for i, (label, val) in enumerate(FUNNEL):
        k = rise(t, t0s[i], 0.7)
        bw = max(14, 900 * val / FUNNEL[0][1] * k)
        by = PY + 62 + i * 104
        rrect(ctx, PX, by, bw, 70, 10)
        rgba(ctx, BLUE if i == 2 else mix(BLUE, WHITE, 0.45), f * clamp(k * 2))
        ctx.fill()
        s = f"<b>{int(round(val * ease(k))):,}</b>  {label}"
        inside = 900 * val / FUNNEL[0][1] > 560           # decided by the bar's final width, so it never jumps
        text(ctx, s, PX + 24 if inside else PX + bw + 20, by + 17, 29, "Roboto", WHITE if inside else INK,
             f * (clamp((k - 0.6) / 0.3) if inside else clamp(k * 1.5)))
    k = rise(t, c("run", "selects the analyses", 0.7), 0.6)
    text(ctx, "<b>299</b> analyses selected, for <b>3</b> meta-analytic maps", PX, PY + 62 + 3 * 104 + 6, 29,
         "Roboto", INK, f * k)
    b = rise(t, swap + 0.15, 0.7)
    browser(ctx, "docs_results-overlay.png", PX, PY + 14 * (1 - b), PW, "localhost  ·  results", b)
    footer(ctx, "Counts and results page: the emotion regulation example review in the Synthesizer docs "
                "(NeuroStore records mode).", rise(t, 0.6, 0.6))


# --------------------------------------------------------------------------- #
# 9. Judges and the protocol
# --------------------------------------------------------------------------- #

def node(ctx, x, y, w, h, title, body, a, icon=None):
    card(ctx, x, y, w, h, a)
    ty = y + 24
    if icon == "person":
        glyph(ctx, "person", x + w / 2, y + 62, 34, BLUE, a)
        text(ctx, title, x + w / 2, y + 112, 28, "Roboto Medium", INK, a, "center")
        return
    if icon == "lock":
        lock(ctx, x + 44, y + h / 2 - 2, 50, BLUE, a)
        text(ctx, title, x + 78, y + h / 2 - 40, 26, "Roboto Medium", INK, a)
        text(ctx, body, x + 78, y + h / 2 - 2, 22, "Roboto", MUTED, a)
        return
    text(ctx, title, x + 24, ty, 29, "Roboto Medium", INK, a)
    text(ctx, body, x + 24, ty + 46, 21.5, "Roboto", MUTED, a, width=w - 44, spacing=1.12)


def s_judges(ctx, t):
    light_page(ctx, "HOW IT WORKS")
    heading(ctx, "Isolated judges. A registered protocol.", t)
    a = rise(t, 0.4, 0.6)
    cy = 420
    node(ctx, 120, cy - 80, 170, 160, "You", "", a, "person")
    for dy, flip in ((-12, False), (12, True)):
        x0, x1 = (298, 332) if not flip else (332, 298)
        arrow(ctx, x0, cy + dy, x1, cy + dy, DIM, a, 3, 10)
    node(ctx, 340, cy - 105, 320, 210, "Orchestrator",
         "The agent you chat with. It plans, launches each stage and reports back. It never judges.", a)
    arrow(ctx, 668, cy, 702, cy, DIM, a, 3, 10)
    p = rise(t, c("judges", "the registered protocol", -0.2), 0.5)
    glow = p * fall(t, c("judges", "And every change"), 0.6)
    if glow > 0:
        rrect(ctx, 704, cy - 86, 242, 172, 18)
        rgba(ctx, ORANGE, 0.9 * glow)
        ctx.set_line_width(5)
        ctx.stroke()
    node(ctx, 710, cy - 80, 230, 160, "Protocol v1", "registered", a, "lock")
    arrow(ctx, 948, cy, 982, cy, DIM, a, 3, 10)
    j = rise(t, c("judges", "separate, isolated"), 0.6)
    rrect(ctx, 990, cy - 150, 500, 300, 18)
    rgba(ctx, BLUE, 0.05 * j)
    ctx.fill_preserve()
    rgba(ctx, BLUE, 0.7 * j)
    ctx.set_line_width(2.5)
    ctx.set_dash([10, 8])
    ctx.stroke()
    ctx.set_dash([])
    text(ctx, "Judges: fresh, isolated sessions", 990, cy - 192, 24, "Roboto Medium", BLUE, j)
    for i in range(6):
        k = rise(t, c("judges", "separate, isolated") + 0.1 + i * 0.08, 0.5)
        x, y = 1006 + (i % 3) * 161, cy - 134 + (i // 3) * 138
        card(ctx, x, y, 146, 122, k, r=12, border=mix(BLUE, WHITE, 0.4), lift=False)
        text(ctx, "Judge", x + 73, y + 14, 25, "Roboto Medium", INK, k, "center")
        d = rise(t, c("judges", "its own batch") + i * 0.08, 0.45)
        glyph(ctx, "doc", x + 40, y + 82 - 10 * (1 - d), 15, BLUE, d)
        text(ctx, "1 batch", x + 62, y + 70, 20, "Roboto", MUTED, d)
    arrow(ctx, 1498, cy, 1532, cy, DIM, a, 3, 10)
    node(ctx, 1540, cy - 80, 260, 160, "Ledger", "Validates and records every decision.", a)
    cap = rise(t, c("judges", "Each one sees only"), 0.5)
    text(ctx, "Each sees only the protocol and its own batch of papers.", 1240, cy + 166, 23, "Roboto", BLUE,
         cap, "center")
    # amendments
    m = rise(t, c("judges", "And every change"), 0.6)
    y = 690
    text(ctx, "Changing the rules", 120, y - 20, 26, "Roboto Medium", INK, m)
    x0, x1 = 420, 1040
    rgba(ctx, LINE, m)
    ctx.set_line_width(4)
    ctx.move_to(x0, y)
    ctx.line_to(x1, y)
    ctx.stroke()
    g = rise(t, c("judges", "a recorded amendment", -0.2), 0.8)
    rgba(ctx, ORANGE, m)
    ctx.move_to(x0, y)
    ctx.line_to(lerp(x0, x1, g), y)
    ctx.stroke()
    for x, label, on in ((x0, "v1", m), (x1, "v2", g if g >= 1 else 0)):
        rgba(ctx, BLUE if x == x0 else ORANGE, max(on, 0.0))
        ctx.arc(x, y, 15, 0, 2 * math.pi)
        ctx.fill()
        text(ctx, label, x, y + 24, 25, "Roboto Medium", INK, on, "center")
    chip(ctx, 562, y - 64, "amendment: approved by you, with a reason", ORANGE, rise(t, c("judges", "a recorded "
         "amendment"), 0.5), 21, 16, 42)
    text(ctx, "Every version is kept. Only the decisions a change affects are judged again.", 1100, y - 34, 23,
         "Roboto", MUTED, g, width=640, spacing=1.15)
    for i, (word, phrase) in enumerate((("Transparent", "transparent"), ("Traceable", "traceable"),
                                        ("Reproducible", "reproducible"))):
        k = rise(t, c("judges", phrase, -0.1), 0.5)
        x = 300 + i * 490
        badge(ctx, x, 880 + 8 * (1 - k), 24, GREEN, k)
        text(ctx, word, x + 44, 850 + 8 * (1 - k), 48, "Roboto Medium", BLUE, k)


# --------------------------------------------------------------------------- #
# 11-13. Why it is better
# --------------------------------------------------------------------------- #

def s_how(ctx, t):
    light_page(ctx, "WHY IT'S BETTER")
    heading(ctx, "Why it beats earlier automated tools", t)
    n = rise(t, c("how", "Two reasons"), 0.5)
    for i, (title, body, phrase) in enumerate((
            ("Your own criteria", "Numbered inclusion and exclusion rules, applied to every paper, as in a "
                                  "manual review.", "It applies your own"),
            ("Individual analyses", "Each analysis in a paper is judged on its own, instead of pooling "
                                    "everything.", "And it selects"))):
        k = rise(t, c("how", phrase), 0.6)
        x, y, w, h = 120 + i * 870, 262, 810, 620
        card(ctx, x, y, w, h, max(n * 0.55, k))
        text(ctx, str(i + 1), x + 48, y + 14, 130, "Roboto Bold", BLUE, max(n * 0.55, k))
        text(ctx, title, x + 52, y + 190 + 10 * (1 - k), 48, "Roboto Medium", INK, k)
        text(ctx, body, x + 52, y + 262, 29, "Roboto", MUTED, k, width=w - 110, spacing=1.18)
        yy = y + 410
        if i == 0:
            for j, (code, label, col, kind) in enumerate((
                    ("I2", "Instructed emotion regulation task", GREEN, "include if"),
                    ("I4", "Whole-brain peak coordinates", GREEN, "include if"),
                    ("E1", "Results only for regions of interest", RED, "exclude if"))):
                r = rise(t, c("how", phrase) + 0.5 + j * 0.25, 0.4)
                ry = yy + j * 60
                chip(ctx, x + 52, ry, code, col, r, 21, 12, 40, font="Roboto Mono")
                text(ctx, label, x + 136, ry + 5, 26, "Roboto", INK, r)
                text(ctx, kind, x + w - 52, ry + 8, 21, "Roboto Medium", col, r, "right")
        else:
            for j in range(7):
                r = rise(t, c("how", phrase) + 0.5 + j * 0.1, 0.4)
                keep = j in (1, 2)
                bx = x + 52 + j * 100
                rrect(ctx, bx, yy + 6, 84, 84, 12)
                rgba(ctx, BLUE if keep else rgb("#e3e9ef"), r)
                ctx.fill()
                (check if keep else cross)(ctx, bx + 42, yy + 49, 26 if keep else 22, WHITE if keep else DIM, r, 5)
            text(ctx, "7 analyses in one paper: 2 selected, 5 excluded", x + 52, yy + 116, 26, "Roboto", INK,
                 rise(t, c("how", phrase) + 1.3, 0.5))


# Li et al. 2018 (PMID 29787789) as NeuroStore has it, with the decisions of the Synthesizer emotion
# regulation example review (~/repos/cbma-workspaces/interactive-records-er, decisions/selection.jsonl).
STUDY_ROWS = [("Main effect of regulation (ANOVA)", 11), ("Increase > maintain", 7), ("Decrease > maintain", 6),
              ("Conjunction", 6), ("Increase > decrease", 2), ("Ventral striatum (PPI)", 6), ("Amygdala (PPI)", 2)]
DECISIONS = [("Excluded: omnibus effect", RED), ("Up-regulation", BLUE), ("Down-regulation", BLUE),
             ("Excluded: conjunction", RED), ("Excluded: no baseline condition", RED),
             ("Excluded: connectivity", RED), ("Excluded: connectivity", RED)]
MAP_OF_ROW = {1: "up_regulation", 2: "down_regulation"}
ROW_Y0, ROW_DY = 168, 58


def s_example(ctx, t):
    light_page(ctx, "WHY IT'S BETTER")
    heading(ctx, "One paper, seven analyses.", t)
    x, y, w = 120, 236, 680
    h = ROW_Y0 + len(STUDY_ROWS) * ROW_DY + 14
    a = rise(t, 0.3, 0.6)
    card(ctx, x, y, w, h, a)
    text(ctx, "Li et al., 2018", x + 34, y + 22, 29, "Roboto Medium", INK, a)
    text(ctx, "The cognitive up- and down-regulation of positive emotion", x + 34, y + 64, 21, "Roboto", MUTED, a)
    text(ctx, "Analyses reported", x + 34, y + 118, 21, "Roboto Medium", MUTED, a)
    text(ctx, "peaks", x + w - 36, y + 118, 21, "Roboto Medium", MUTED, a, "right")
    when = {1: c("example", "one to the up-regulation"), 2: c("example", "one to down-regulation")}
    rest = [i for i in range(len(STUDY_ROWS)) if i not in when]
    for n, i in enumerate(rest):
        when[i] = c("example", "and excludes") + n * 0.22
    sweep = c("example", "It reports seven")
    maps = {"up_regulation": (296, "Up-regulation map"), "down_regulation": (590, "Down-regulation map")}
    for i, (label, peaks) in enumerate(STUDY_ROWS):
        ry = y + ROW_Y0 + i * ROW_DY
        mid = ry + 16
        col = DECISIONS[i][1]
        k = rise(t, when[i], 0.5)
        counted = rise(t, sweep + i * 0.12, 0.3) * fall(t, sweep + 1.6, 0.5)
        if counted > 0 or k > 0:
            rrect(ctx, x + 18, ry - 10, w - 36, 52, 10)
            rgba(ctx, col if k > 0 else BLUE, 0.10 * max(counted, k))
            ctx.fill_preserve()
            rgba(ctx, col if k > 0 else BLUE, 0.8 * k)
            ctx.set_line_width(2)
            ctx.stroke()
            ctx.new_path()
        text(ctx, esc(label), x + 36, ry, 25, "Roboto", INK, a)
        text(ctx, str(peaks), x + w - 36, ry + 2, 23, "Roboto Mono", MUTED, a, "right")
        arrow(ctx, x + w + 10, mid, lerp(x + w + 10, x + w + 62, k), mid, col, k, 3, 11)
        pill(ctx, x + w + 72, mid - 23, 392, 46, col, k, DECISIONS[i][0], 22)
        if i in MAP_OF_ROW:
            by = maps[MAP_OF_ROW[i]][0]
            arrow(ctx, x + w + 474, mid, 1332, by + 112, BLUE, k * 0.8, 3, 12)
    for key, (by, label) in maps.items():
        m = rise(t, when[1 if key == "up_regulation" else 2] + 0.3, 0.7)
        card(ctx, 1345, by - 46, 455, 286, m)
        text(ctx, label, 1372, by - 30, 25, "Roboto Medium", BLUE, m)
        brain(ctx, f"synthesizer_{key}_lateral", 1420, by + 8, 300, m)
    q = rise(t, c("example", "each with a reason", 0.9), 0.6)
    yy = 880
    card(ctx, 120, yy + 10 * (1 - q), 1680, 84, q, fill=rgb("#fdf3f2"), border=rgb("#f1c9c6"), lift=False)
    badge(ctx, 168, yy + 42 + 10 * (1 - q), 19, RED, q, "cross")
    text(ctx, "A keyword-based synthesis pools all seven into a single map.", 206, yy + 23 + 10 * (1 - q), 30,
         "Roboto", INK, q)
    footer(ctx, "Li et al., Biol Psychol 2018, as indexed in NeuroStore. Decisions and maps: the emotion "
                "regulation example review in the Synthesizer docs.", a)


SCORES = json.loads((ASSETS / "map_scores.json").read_text())["down_regulation"]


def s_maps(ctx, t):
    light_page(ctx, "WHY IT'S BETTER")
    heading(ctx, "Down-regulating emotion: one question, three syntheses.", t)
    cols = [("Synthesizer", "synthesizer_down_regulation", BLUE, SCORES["synthesizer"], c("maps", "a map")),
            ("Expert meta-analysis", "reference_decrease", ORANGE, None, c("maps", "the experts'", -0.5)),
            ("Keyword-based", "baseline_all", GREY, SCORES["keyword"], c("maps", "The keyword-based"))]
    for i, (label, name, col, score, t0) in enumerate(cols):
        k = rise(t, t0, 0.8)
        cx = 400 + i * 560
        text(ctx, label, cx, 248, 38, "Roboto Medium", col, k, "center")
        rgba(ctx, col, k)
        ctx.rectangle(cx - 36, 302, 72, 4)
        ctx.fill()
        brain(ctx, f"{name}_lateral", cx - 205, 326 + 10 * (1 - k), 410, k)
        brain(ctx, f"{name}_medial", cx - 165, 634 + 10 * (1 - k), 330, k)
        if score:
            d = rise(t, t0 + (0.9 if i == 0 else 0.7), 0.6)
            text(ctx, "agreement with the expert map", cx, 884, 22, "Roboto", MUTED, d, "center")
            text(ctx, f"Dice <b>{score['dice']:.2f}</b>   ·   r = <b>{score['r']:.2f}</b>", cx, 916, 34, "Roboto",
                 col if i == 0 else INK, d, "center")
        else:
            d = rise(t, t0 + 0.5, 0.6)
            text(ctx, "the published reference", cx, 884, 22, "Roboto", MUTED, d, "center")
            text(ctx, "Morawetz et al., 2022", cx, 916, 30, "Roboto", INK, d, "center")
    footer(ctx, "Dice: overlap of FDR-thresholded maps (z &gt; 1.96). r: correlation of unthresholded maps. "
                "Keyword-based: every analysis of every study the search matched.", rise(t, 1.0, 0.6))


# --------------------------------------------------------------------------- #
# 14. Evidence
# --------------------------------------------------------------------------- #

with open(ASSETS / "fig4_points.csv") as fh:
    FIG4 = [(float(r["baseline_r2"]), float(r["pipeline_r2"])) for r in csv.DictReader(fh)]


def scatter(ctx, t, a, x, y, size):
    card(ctx, x - 110, y - 40, size + 170, size + 150, a)
    rgba(ctx, LINE, a)
    ctx.set_line_width(1.5)
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        ctx.move_to(x + size * v, y)
        ctx.line_to(x + size * v, y + size)
        ctx.move_to(x, y + size - size * v)
        ctx.line_to(x + size, y + size - size * v)
    ctx.stroke()
    d = rise(t, 0.2, 0.8)
    rgba(ctx, DIM, a)
    ctx.set_line_width(2)
    ctx.set_dash([8, 8])
    ctx.move_to(x, y + size)
    ctx.line_to(x + size * d, y + size - size * d)
    ctx.stroke()
    ctx.set_dash([])
    for v in (0, 0.5, 1.0):
        text(ctx, f"{v:g}", x + size * v, y + size + 10, 21, "Roboto", MUTED, a, "center")
        text(ctx, f"{v:g}", x - 14, y + size - size * v - 13, 21, "Roboto", MUTED, a, "right")
    text(ctx, "Search-only automation  (r² with the expert map)", x + size / 2, y + size + 46, 23, "Roboto",
         MUTED, a, "center")
    ctx.save()
    ctx.translate(x - 84, y + size / 2)
    ctx.rotate(-math.pi / 2)
    text(ctx, "With LLM-guided selection  (r² with the expert map)", 0, 0, 23, "Roboto", MUTED, a, "center")
    ctx.restore()
    for i, (bx, ay) in enumerate(sorted(FIG4, key=lambda p: p[1] - p[0])):
        k = rise(t, 0.7 + i * 0.06, 0.5)
        if k <= 0:
            continue
        ctx.arc(x + size * bx, y + size - size * ay, 11 * (0.4 + 0.6 * k), 0, 2 * math.pi)
        rgba(ctx, BLUE if ay > bx else GREY, a * k * 0.9)
        ctx.fill_preserve()
        rgba(ctx, WHITE, a * k)
        ctx.set_line_width(2)
        ctx.stroke()
    text(ctx, "above the line: closer to the expert map", x + 18, y + 12, 21, "Roboto Medium", BLUE,
         a * rise(t, 2.6, 0.6))


USER_RUNS = [("Emotion regulation, down-regulation", "0.91"), ("Gray matter in PTSD", "0.87")]


def s_evidence(ctx, t):
    light_page(ctx, "EVIDENCE")
    heading(ctx, "Tested against expert meta-analyses", t)
    wins, n = sum(1 for b, p in FIG4 if p > b), len(FIG4)
    s0 = c("validation", "a benchmark")
    scatter(ctx, t - s0, rise(t, s0 - 0.2, 0.6), 250, 290, 560)
    x = 1010
    k = rise(t, c("validation", "twenty-six"), 0.6)
    text(ctx, f"{wins} of {n}", x, 232 + 12 * (1 - k), 112, "Roboto Bold", BLUE, k)
    text(ctx, "meta-analyses came closer to the experts' map than search-only automation", x + 4, 368, 29,
         "Roboto Light", INK, k, width=760, spacing=1.15)
    m = rise(t, c("validation", "than search-only"), 0.6)
    pm, bm = sum(p for _, p in FIG4) / n, sum(b for b, _ in FIG4) / n
    text(ctx, f"r²  {pm:.2f}", x, 478, 64, "Roboto Bold", BLUE, m)
    text(ctx, f"vs  {bm:.2f}", x + 330, 478, 64, "Roboto Bold", GREY, m)
    text(ctx, "mean agreement with the published maps", x + 4, 562, 26, "Roboto Light", INK, m)
    u = rise(t, c("users", None, -0.2), 0.6)
    y = 640 + 14 * (1 - u)
    card(ctx, x, y, 790, 272, u)
    text(ctx, "Reviews planned from scratch by new users", x + 34, y + 24, 28, "Roboto Medium", INK, u)
    for i, (label, r) in enumerate(USER_RUNS):
        ry = y + 84 + i * 58
        text(ctx, label, x + 34, ry, 27, "Roboto", INK, u)
        text(ctx, f"r = <b>{r}</b>", x + 756, ry - 4, 34, "Roboto", BLUE,
             rise(t, c("users", "at up to", -0.3) + i * 0.3, 0.5), "right")
    text(ctx, "Correlation with the experts' map. The other two emotion regulation maps: 0.66 and 0.71.",
         x + 34, y + 206, 21, "Roboto", MUTED, u, width=720, spacing=1.15)
    footer(ctx, f"NeuroMetaBench: {n} meta-analyses from 8 published reviews, run with AutoNIMA, the pipeline "
                "Synthesizer implements as agent skills (de la Vega et al., bioRxiv 2026). As agent skills: no "
                "significant loss of accuracy in 3 of 3 setups.", rise(t, s0, 0.6))


# --------------------------------------------------------------------------- #
# 15-16. Get started
# --------------------------------------------------------------------------- #

TERM = [("/plugin marketplace add neurostuff/synthesizer", "Marketplace added"),
        ("/plugin install synthesizer@synthesizer", "Synthesizer installed"),
        ("Plan a meta-analysis of emotion regulation", None)]
CPS = 36


def s_cta(ctx, t):
    blue_page(ctx)
    k = rise(t, 0.2, 0.6)
    text(ctx, spaced("GET STARTED"), 124, 150, 28, "Roboto Medium", ORANGE_L, k)
    text(ctx, "Try it today.", 118, 186 + 14 * (1 - k), 96, "Roboto Medium", WHITE, k)
    a = rise(t, 0.5, 0.7)
    x, y, w, h = 120, 356, 1060, 440
    shadow(ctx, x, y, w, h, 18, a, 2)
    rrect(ctx, x, y, w, h, 18)
    rgba(ctx, rgb("#0b1e31"), a)
    ctx.fill()
    for i, col in enumerate((rgb("#f26b5e"), rgb("#f5bf4f"), rgb("#5fc454"))):
        rgba(ctx, col, a)
        ctx.arc(x + 32 + i * 24, y + 30, 7, 0, 2 * math.pi)
        ctx.fill()
    text(ctx, "Claude Code", x + w / 2, y + 17, 21, "Roboto Medium", rgb("#8ba3ba"), a, "center")
    starts = [c("cta", "Add the Synthesizer")]
    starts.append(starts[0] + len(TERM[0][0]) / CPS + 0.75)
    starts.append(max(c("cta", "and describe"), starts[1] + len(TERM[1][0]) / CPS + 0.75))
    ly = y + 92
    for i, (cmd, done) in enumerate(TERM):
        if t < starts[i]:
            if i == 0:
                text(ctx, "&gt;", x + 40, ly, 28, "Roboto Mono", ORANGE_L, a)
                text(ctx, caret(t), x + 76, ly, 28, "Roboto Mono", WHITE, a)
            break
        s = typed(cmd, t, starts[i], CPS)
        end = starts[i] + len(cmd) / CPS
        live = t < end + (0.3 if done else 1e9)
        text(ctx, "&gt;", x + 40, ly, 28, "Roboto Mono", ORANGE_L, a)
        text(ctx, esc(s) + (caret(t) if live else ""), x + 76, ly, 28, "Roboto Mono", WHITE, a)
        ly += 52
        if done:
            d = rise(t, end + 0.3, 0.3)
            check(ctx, x + 88, ly + 17, 20, rgb("#6fd08c"), a * d, 4)
            text(ctx, done, x + 116, ly, 26, "Roboto Mono", rgb("#6fd08c"), a * d)
            ly += 66
    text(ctx, "Also for Codex, Gemini CLI, Cursor and Antigravity.", 124, 826, 27, "Roboto", WHITE, 0.85 * a)
    r = rise(t, 0.8, 0.8)
    cx = 1525
    family_icon(ctx, "synthesizer", cx, 420 + 14 * (1 - r), 210, r)
    text(ctx, "Synthesizer", cx, 556, 60, "Roboto Medium", WHITE, r, "center")
    text(ctx, "Free and open source", cx, 634, 27, "Roboto", WHITE, 0.85 * r, "center")
    u = rise(t, c("cta", "and describe", -0.4), 0.6)
    label = "neurostuff.github.io/synthesizer"
    tw, th = text_size(ctx, label, 29, "Roboto Medium")
    rrect(ctx, cx - tw / 2 - 34, 706, tw + 68, th + 34, (th + 34) / 2)
    rgba(ctx, WHITE, u)
    ctx.fill()
    text(ctx, label, cx, 723, 29, "Roboto Medium", BLUE, u, "center")
    footer(ctx, "Illustrative: the install commands are the ones in the docs; the replies are paraphrased.",
           0.6 * a, WHITE)


def s_outro(ctx, t):
    blue_page(ctx, band=250)
    p = rise(t, 0.2, 0.8)
    size = 150
    tw, _ = text_size(ctx, "synthesizer", size * 0.66, "Roboto Light")
    total = size * 1.28 + tw
    wordmark(ctx, (W - total) / 2, 300 + 16 * (1 - p), size, p)
    q = rise(t, c("outro", "Part of"), 0.7)
    text(ctx, "Part of the Neurosynth family", W / 2, 510, 46, "Roboto Light", WHITE, q, "center")
    r = rise(t, c("outro", "Part of", 0.5), 0.7)
    text(ctx, "neurostuff.github.io/synthesizer", W / 2, 610, 32, "Roboto Medium", ORANGE_L, r, "center")
    family_row(ctx, H - 125, [rise(t, 0.5 + i * 0.2, 0.6) for i in range(3)], 76, subs=False, gap=110)


# --------------------------------------------------------------------------- #
# Schedule
# --------------------------------------------------------------------------- #

FADE = 0.5
# (name, scene, narration lines, seconds before the first line, seconds after the last, gap between lines)
PLAN = [("title", s_title, ["title"], 1.5, 1.6, 0),
        ("why", s_why, ["why"], 0.7, 0.9, 0),
        ("manual", s_manual, ["manual"], 0.7, 1.1, 0),
        ("compose", s_compose, ["compose"], 0.7, 0.9, 0),
        ("auto", s_auto, ["auto"], 0.7, 1.0, 0),
        ("intro", s_intro, ["intro"], 0.9, 1.4, 0),
        ("agent", s_agent, ["agent"], 0.7, 1.1, 0),
        ("walk1", s_walk1, ["chat", "plan", "protocol", "pilot"], 0.8, 1.0, 0.75),
        ("judges", s_judges, ["judges"], 0.8, 1.2, 0),
        ("walk2", s_walk2, ["run"], 0.7, 1.4, 0),
        ("how", s_how, ["how"], 0.7, 1.2, 0),
        ("example", s_example, ["example"], 0.8, 2.6, 0),
        ("maps", s_maps, ["maps"], 0.8, 1.8, 0),
        ("evidence", s_evidence, ["validation", "users"], 0.8, 1.6, 0.6),
        ("cta", s_cta, ["cta"], 0.8, 2.6, 0),
        ("outro", s_outro, ["outro"], 0.9, 2.4, 0)]
SCENES, CUES = [], []            # (name, start, end, scene); (seconds, narration key)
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
    out = 1 - ease((t - (DURATION - 1.0)) / 1.0)      # fade the last second to navy
    if out < 1:
        rgba(ctx, NAVY, 1 - out)
        ctx.paint()
    surf.flush()
    return bytes(surf.get_data())


def frame(i):
    return render(i / FPS)


def mix_narration(out: Path) -> None:
    """Place each clip at its cue on one track the length of the video, then normalize it to
    -16 LUFS for the web. Clips are placed by sample offset: an ffmpeg adelay/amix graph shifted
    every clip by the first cue's delay."""
    rate = 48000
    track = bytearray(2 * int(round(DURATION * rate)))
    for at, key in CUES:
        pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(AUDIO / CLIPS[key]["file"]), "-af",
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
    # Two-pass loudnorm in linear mode: one gain for the whole track, so pauses stay silent.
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
    narrated = bool(CLIPS) and not args.silent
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
