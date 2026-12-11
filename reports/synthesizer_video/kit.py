"""Drawing kit for the Synthesizer intro video: editorial Neurosynth-family theme.

Visual system:
- Deep architectural navy (#0b1d33) for hero, pivot, and finale bookends so the video contrasts
  cleanly when embedded on both Neurosynth Compose (#0077b6 hero) and the Synthesizer docs
  (#ffffff gallery ground) without synthetic dark-mode neon glows.
- Cool-slate content ground (#eaf0f6) with editorial whitespace and crisp 1 px hairline rules
  rather than stacked drop-shadow cards, decorative pills, or fake website navbars.
- Typography matching the Synthesizer docs: Source Serif 4 strictly for primary display titles
  and the Synthesizer wordmark; IBM Plex Sans across all UI labels, subheads, and body copy;
  Roboto Mono solely for terminal commands and paths.
"""

import json
import math
from pathlib import Path

import cairo
import gi

gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
gi.require_foreign("cairo")
from gi.repository import Pango, PangoCairo  # noqa: E402

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
AUDIO = HERE / "audio"
W, H, FPS = 1920, 1080, 30


def rgb(h):
    return tuple(int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))


# Neurosynth family palette + Synthesizer editorial surfaces.
BLUE, BLUE_L, NAVY = rgb("#0077b6"), rgb("#0096c7"), rgb("#023e8a")
CERULEAN = rgb("#0b5ea8")
DARK_TOP, DARK_BOT, DARK_BAND = rgb("#0b1d33"), rgb("#0e2540"), rgb("#081526")
ORANGE, ORANGE_L = rgb("#d97718"), rgb("#ef9b45")
WHITE = (1.0, 1.0, 1.0)
PAPER = rgb("#eaf0f6")          # cool-slate content ground (contrasts cleanly on white docs)
SURFACE = rgb("#dfe8f1")        # quiet secondary tint for summary bands
CARD_BG = WHITE
INK = rgb("#102436")
MUTED = rgb("#465a6e")
DIM = rgb("#6b7f93")
LINE = rgb("#c5d3e0")
TINT = rgb("#ddecf7")
GREEN = rgb("#1f8247")
RED = rgb("#c43e3a")
GREY = rgb("#68798a")

# Typography: 2 core families (Source Serif 4 for display + wordmark, IBM Plex Sans for everything else),
# plus Roboto Mono strictly for terminal/code.
FONT_SERIF = "Source Serif 4 SemiBold"
FONT_SANS = "IBM Plex Sans"
FONT_MED = "IBM Plex Sans Medium"
FONT_BOLD = "IBM Plex Sans SemiBold"
FONT_MONO = "Roboto Mono"

# --------------------------------------------------------------------------- #
# Narration timing
# --------------------------------------------------------------------------- #

CLIPS = json.loads((AUDIO / "clips.json").read_text()) if (AUDIO / "clips.json").exists() else {}
ESTIMATE = 0.062                # ~155 wpm when a line has no matching clip yet


def _active_clip(key):
    """Use the cached audio clip only if its text still matches narration.LINES[key]."""
    from narration import LINES
    clip = CLIPS.get(key)
    if clip and key in LINES and clip.get("text") == LINES[key]:
        return clip
    return None


def speech(key):
    """Seconds the line takes."""
    clip = _active_clip(key)
    if clip:
        return clip["seconds"]
    from narration import LINES
    return len(LINES[key]) * ESTIMATE


def said(key, phrase):
    """Seconds into the line `key` at which `phrase` starts being spoken."""
    clip = _active_clip(key)
    if clip:
        text, starts = clip["text"], clip.get("starts")
    else:
        from narration import LINES
        text, starts = LINES[key], None
    i = text.find(phrase)
    if i < 0:
        raise KeyError(f"{phrase!r} is not in the line {key!r}")
    if starts:
        return starts[i]
    return speech(key) * i / max(1, len(text))


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def rise(t, t0, d=0.45):
    """0 before t0, eased to 1 over d seconds."""
    return ease_out((t - t0) / d)


def fall(t, t0, d=0.35):
    """1 before t0, eased to 0 over d seconds."""
    return 1 - ease((t - t0) / d)


def lerp(a, b, x):
    return a + (b - a) * x


def mix(c0, c1, x):
    return tuple(lerp(a, b, x) for a, b in zip(c0, c1))


# --------------------------------------------------------------------------- #
# Text
# --------------------------------------------------------------------------- #

FONT_OPTIONS = cairo.FontOptions()
FONT_OPTIONS.set_hint_style(cairo.HINT_STYLE_NONE)
FONT_OPTIONS.set_hint_metrics(cairo.HINT_METRICS_OFF)
FONT_OPTIONS.set_antialias(cairo.ANTIALIAS_GRAY)


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def rgba(ctx, c, a=1.0):
    ctx.set_source_rgba(c[0], c[1], c[2], a)


def layout_for(ctx, s, size, font=FONT_SANS, width=None, align="left", spacing=None):
    lay = PangoCairo.create_layout(ctx)
    PangoCairo.context_set_font_options(lay.get_context(), FONT_OPTIONS)
    fd = Pango.FontDescription.from_string(font)
    fd.set_absolute_size(size * Pango.SCALE)
    lay.set_font_description(fd)
    if width:
        lay.set_width(int(width * Pango.SCALE))
        lay.set_wrap(Pango.WrapMode.WORD)
    lay.set_alignment({"left": Pango.Alignment.LEFT, "center": Pango.Alignment.CENTER,
                       "right": Pango.Alignment.RIGHT}[align])
    if spacing:
        lay.set_line_spacing(spacing)
    lay.set_markup(s, -1)
    return lay


def text(ctx, s, x, y, size, font=FONT_SANS, color=INK, alpha=1.0, align="left", width=None, spacing=None):
    """Draw Pango markup with its top edge at y; x is the left edge, centre or right edge per
    align. Returns (width, height)."""
    if alpha <= 0:
        return 0, 0
    lay = layout_for(ctx, s, size, font, width, align, spacing)
    w, h = lay.get_pixel_size()
    span = width or w
    left = {"left": x, "center": x - span / 2, "right": x - span}[align]
    rgba(ctx, color, alpha)
    ctx.move_to(left, y)
    PangoCairo.show_layout(ctx, lay)
    ctx.new_path()
    return w, h


def text_size(ctx, s, size, font=FONT_SANS, width=None):
    return layout_for(ctx, s, size, font, width).get_pixel_size()


def tight(s, tracking=-900):
    return f"<span letter_spacing='{tracking}'>{s}</span>"


# --------------------------------------------------------------------------- #
# Shapes & Hairlines
# --------------------------------------------------------------------------- #

def hrule(ctx, x, y, w, color=LINE, alpha=1.0, lw=1.5):
    if alpha <= 0:
        return
    rgba(ctx, color, alpha)
    ctx.rectangle(x, y, w, lw)
    ctx.fill()


def vrule(ctx, x, y, h, color=LINE, alpha=1.0, lw=1.5):
    if alpha <= 0:
        return
    rgba(ctx, color, alpha)
    ctx.rectangle(x, y, lw, h)
    ctx.fill()


def rrect(ctx, x, y, w, h, r):
    r = max(0, min(r, w / 2, h / 2))
    ctx.new_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def shadow(ctx, x, y, w, h, r, alpha=1.0, depth=1.0):
    for i, a in enumerate((0.026, 0.022, 0.016)):
        g = (i + 1) * 3.0 * depth
        rrect(ctx, x - g, y - g + 4 * depth, w + 2 * g, h + 2 * g, r + g)
        rgba(ctx, (0.04, 0.10, 0.18), a * alpha)
        ctx.fill()


def card(ctx, x, y, w, h, alpha=1.0, r=10, fill=CARD_BG, border=LINE, lift=False):
    """Crisp flat editorial container (shadow off by default; reserve lift for real app windows)."""
    if alpha <= 0:
        return
    if lift:
        shadow(ctx, x, y, w, h, r, alpha)
    rrect(ctx, x, y, w, h, r)
    rgba(ctx, fill, alpha)
    ctx.fill_preserve()
    if border:
        rgba(ctx, border, alpha)
        ctx.set_line_width(1.5)
        ctx.stroke()
    ctx.new_path()


def check(ctx, cx, cy, s, color, alpha=1.0, width=4.5):
    if alpha <= 0:
        return
    ctx.save()
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.set_line_width(width)
    rgba(ctx, color, alpha)
    ctx.move_to(cx - s * 0.48, cy)
    ctx.line_to(cx - s * 0.12, cy + s * 0.36)
    ctx.line_to(cx + s * 0.52, cy - s * 0.40)
    ctx.stroke()
    ctx.restore()


def cross(ctx, cx, cy, s, color, alpha=1.0, width=4.5):
    if alpha <= 0:
        return
    ctx.save()
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_width(width)
    rgba(ctx, color, alpha)
    for sx in (-1, 1):
        ctx.move_to(cx - s * 0.36, cy - sx * s * 0.36)
        ctx.line_to(cx + s * 0.36, cy + sx * s * 0.36)
    ctx.stroke()
    ctx.restore()


def arrow(ctx, x0, y0, x1, y1, color, alpha=1.0, width=2.5, head=12):
    if alpha <= 0:
        return
    ctx.save()
    rgba(ctx, color, alpha)
    ctx.set_line_width(width)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ang = math.atan2(y1 - y0, x1 - x0)
    ctx.move_to(x0, y0)
    ctx.line_to(x1 - math.cos(ang) * head * 0.6, y1 - math.sin(ang) * head * 0.6)
    ctx.stroke()
    ctx.move_to(x1, y1)
    ctx.line_to(x1 - head * math.cos(ang - 0.45), y1 - head * math.sin(ang - 0.45))
    ctx.line_to(x1 - head * math.cos(ang + 0.45), y1 - head * math.sin(ang + 0.45))
    ctx.close_path()
    ctx.fill()
    ctx.restore()


def lock(ctx, cx, cy, s, color, alpha=1.0):
    """A padlock about s tall, centred on (cx, cy)."""
    if alpha <= 0:
        return
    ctx.save()
    rgba(ctx, color, alpha)
    ctx.set_line_width(s * 0.13)
    ctx.arc(cx, cy - s * 0.12, s * 0.24, math.pi, 2 * math.pi)
    ctx.line_to(cx + s * 0.24, cy)
    ctx.move_to(cx - s * 0.24, cy - s * 0.12)
    ctx.line_to(cx - s * 0.24, cy)
    ctx.stroke()
    rrect(ctx, cx - s * 0.38, cy - s * 0.02, s * 0.76, s * 0.52, s * 0.09)
    ctx.fill()
    ctx.restore()


# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #

IMAGES = {}


def image(name):
    if name not in IMAGES:
        IMAGES[name] = cairo.ImageSurface.create_from_png(str(ASSETS / name))
    return IMAGES[name]


def paste(ctx, name, x, y, w, alpha=1.0, crop=None, radius=0):
    img = image(name)
    cl, ct, cw, ch = crop or (0, 0, img.get_width(), img.get_height())
    s = w / cw
    h = ch * s
    if alpha <= 0:
        return h
    ctx.save()
    if radius:
        rrect(ctx, x, y, w, h, radius)
    else:
        ctx.rectangle(x, y, w, h)
    ctx.clip()
    ctx.translate(x, y)
    ctx.scale(s, s)
    ctx.set_source_surface(img, -cl, -ct)
    ctx.get_source().set_filter(cairo.FILTER_BEST)
    ctx.paint_with_alpha(alpha)
    ctx.restore()
    return h


def browser(ctx, name, x, y, w, url, alpha=1.0, crop=None):
    """A real application screenshot in a restrained browser window."""
    img = image(name)
    cl, ct, cw, ch = crop or (0, 0, img.get_width(), img.get_height())
    s = w / cw
    h, bar = ch * s, 40
    if alpha > 0:
        shadow(ctx, x, y, w, h + bar, 10, alpha, 1.2)
        rrect(ctx, x, y, w, h + bar, 10)
        rgba(ctx, rgb("#dde6ef"), alpha)
        ctx.fill()
        for i in range(3):
            rgba(ctx, DIM, 0.45 * alpha)
            ctx.arc(x + 24 + i * 19, y + bar / 2, 5.5, 0, 2 * math.pi)
            ctx.fill()
        text(ctx, esc(url), x + w / 2, y + 10, 16, FONT_SANS, MUTED, alpha, "center")
        ctx.save()
        ctx.rectangle(x, y + bar, w, h)
        ctx.clip()
        rgba(ctx, WHITE, alpha)
        ctx.paint()
        ctx.translate(x, y + bar)
        ctx.scale(s, s)
        ctx.set_source_surface(img, -cl, -ct)
        ctx.get_source().set_filter(cairo.FILTER_BEST)
        ctx.paint_with_alpha(alpha)
        ctx.restore()
        rrect(ctx, x, y, w, h + bar, 10)
        rgba(ctx, LINE, alpha)
        ctx.set_line_width(1.5)
        ctx.stroke()

    def to_screen(px, py):
        return x + (px - cl) * s, y + bar + (py - ct) * s
    return h + bar, to_screen


def brain(ctx, name, x, y, w, alpha=1.0):
    return paste(ctx, f"brain_{name}_crop.png", x, y, w, alpha)


# --------------------------------------------------------------------------- #
# Page furniture (zero eyebrows, zero fake navbars, clean hairline restraint)
# --------------------------------------------------------------------------- #

def synth_icon(ctx, cx, cy, size, alpha=1.0, ring=None):
    if alpha <= 0:
        return
    paste(ctx, "icon_synthesizer.png", cx - size / 2, cy - size / 2, size, alpha)
    if ring:
        rgba(ctx, ring, alpha)
        ctx.set_line_width(max(1.8, size * 0.022))
        ctx.arc(cx, cy, size / 2, 0, 2 * math.pi)
        ctx.stroke()


def wordmark(ctx, x, y, size, alpha=1.0, color=WHITE, logo=True, ring=None):
    if logo:
        synth_icon(ctx, x + size / 2, y + size / 2, size, alpha, ring=ring)
    tx = x + (size * 1.24 if logo else 0)
    fs = size * 0.68
    tw, th = text_size(ctx, tight("Synthesizer", -1200), fs, FONT_SERIF)
    text(ctx, tight("Synthesizer", -1200), tx, y + (size - th) / 2 - size * 0.02, fs, FONT_SERIF, color, alpha)
    return tx - x + tw


def progress_bar(ctx, frac, dark=False):
    if frac is None:
        return
    rgba(ctx, WHITE if dark else BLUE, 0.12)
    ctx.rectangle(0, H - 4, W, 4)
    ctx.fill()
    rgba(ctx, BLUE_L if dark else BLUE, 0.85)
    ctx.rectangle(0, H - 4, W * clamp(frac), 4)
    ctx.fill()


def light_page(ctx, progress=None):
    """Calm cool-slate ground with top brand edge, subtle corner mark, and zero eyebrow clutter."""
    rgba(ctx, PAPER)
    ctx.paint()
    rgba(ctx, BLUE)
    ctx.rectangle(0, 0, W, 3)
    ctx.fill()
    # Quiet brand mark top-right (sentence-case serif, no fake nav links)
    tw, _ = text_size(ctx, "Synthesizer", 23, FONT_SERIF)
    rx = W - 120 - tw
    synth_icon(ctx, rx - 22, 54, 30, 0.92)
    text(ctx, "Synthesizer", rx, 39, 23, FONT_SERIF, INK, 0.82)
    progress_bar(ctx, progress, dark=False)


def dark_page(ctx, band=0, progress=None):
    """Clean architectural midnight-navy backdrop (no synthetic radial neon glow)."""
    g = cairo.LinearGradient(0, 0, 0, H)
    g.add_color_stop_rgb(0, *DARK_TOP)
    g.add_color_stop_rgb(1, *DARK_BOT)
    ctx.set_source(g)
    ctx.paint()
    if band:
        rgba(ctx, DARK_BAND)
        ctx.rectangle(0, H - band, W, band)
        ctx.fill()
        rgba(ctx, WHITE, 0.12)
        ctx.rectangle(0, H - band, W, 1.5)
        ctx.fill()
    progress_bar(ctx, progress, dark=True)


def heading(ctx, s, t, t0=0.10, y=54, size=56, color=INK, width=1480):
    """Sections open directly with their display headline — no pre-heading eyebrow."""
    p = rise(t, t0, 0.5)
    return text(ctx, tight(s, -900), 120, y + 10 * (1 - p), size, FONT_SERIF, color, p, width=width)


def footer(ctx, s, alpha=1.0, color=DIM):
    _, h = text_size(ctx, s, 18, FONT_SANS, 1680)
    text(ctx, s, 120, H - 24 - h, 18, FONT_SANS, color, alpha, width=1680)
