"""Drawing kit for the Synthesizer intro video: theme, timing, text, shapes, images.

The look follows the Neurosynth Compose landing page: its blue (#0077b6), navy (#023e8a) and
orange (#ef8a24) from the frontend's MUI theme, Roboto, a blue hero with white type, and white
content areas with soft cards. Needs pycairo and PyGObject (Pango, PangoCairo).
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


# Neurosynth Compose's palette (neurosynth-frontend/src/index.tsx).
BLUE, BLUE_L, NAVY = rgb("#0077b6"), rgb("#0096c7"), rgb("#023e8a")
ORANGE, ORANGE_L = rgb("#ef8a24"), rgb("#f6b26b")
WHITE = (1.0, 1.0, 1.0)
PAPER = rgb("#f4f8fb")          # content background
INK = rgb("#12283a")
MUTED = rgb("#51657a")
DIM = rgb("#8496a8")
LINE = rgb("#d5dee7")
TINT = rgb("#e6f1f8")           # light blue fill
GREEN = rgb("#2e9d57")
RED = rgb("#d9534f")
GREY = rgb("#7d8b99")

# --------------------------------------------------------------------------- #
# Narration timing
# --------------------------------------------------------------------------- #

CLIPS = json.loads((AUDIO / "clips.json").read_text()) if (AUDIO / "clips.json").exists() else {}
ESTIMATE = 0.066                # seconds per character, when a line has no clip yet


def speech(key):
    """Seconds the line takes."""
    if key in CLIPS:
        return CLIPS[key]["seconds"]
    from narration import LINES
    return len(LINES[key]) * ESTIMATE


def said(key, phrase):
    """Seconds into the line `key` at which `phrase` starts being spoken."""
    if key in CLIPS:
        text, starts = CLIPS[key]["text"], CLIPS[key].get("starts")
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


def rise(t, t0, d=0.5):
    """0 before t0, eased to 1 over d seconds."""
    return ease_out((t - t0) / d)


def fall(t, t0, d=0.4):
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


def layout_for(ctx, s, size, font="Roboto", width=None, align="left", spacing=None):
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


def text(ctx, s, x, y, size, font="Roboto", color=INK, alpha=1.0, align="left", width=None, spacing=None):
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


def text_size(ctx, s, size, font="Roboto", width=None):
    return layout_for(ctx, s, size, font, width).get_pixel_size()


def spaced(s, tracking=2600):
    return f"<span letter_spacing='{tracking}'>{s}</span>"


# --------------------------------------------------------------------------- #
# Shapes
# --------------------------------------------------------------------------- #

def rrect(ctx, x, y, w, h, r):
    r = max(0, min(r, w / 2, h / 2))
    ctx.new_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def shadow(ctx, x, y, w, h, r, alpha=1.0, depth=1.0):
    for i, a in enumerate((0.030, 0.030, 0.025, 0.020)):
        g = (i + 1) * 3.0 * depth
        rrect(ctx, x - g, y - g + 5 * depth, w + 2 * g, h + 2 * g, r + g)
        rgba(ctx, (0.05, 0.15, 0.25), a * alpha)
        ctx.fill()


def card(ctx, x, y, w, h, alpha=1.0, r=14, fill=WHITE, border=LINE, lift=True):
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


def pill(ctx, x, y, w, h, color, alpha=1.0, label=None, size=22, fill=0.12, font="Roboto Medium", ink=None):
    """A rounded tag with its top-left at (x, y)."""
    if alpha <= 0:
        return
    rrect(ctx, x, y, w, h, h / 2)
    rgba(ctx, color, fill * alpha)
    ctx.fill_preserve()
    rgba(ctx, color, alpha)
    ctx.set_line_width(2)
    ctx.stroke()
    if label:
        _, th = text_size(ctx, label, size, font)
        text(ctx, label, x + w / 2, y + (h - th) / 2, size, font, ink or color, alpha, "center")


def chip(ctx, x, y, label, color, alpha=1.0, size=24, pad=22, h=52, solid=False, font="Roboto Medium"):
    """A tag sized to its label. Returns its width."""
    w = text_size(ctx, label, size, font)[0] + 2 * pad
    if alpha > 0:
        rrect(ctx, x, y, w, h, h / 2)
        if solid:
            rgba(ctx, color, alpha)
            ctx.fill()
        else:
            rgba(ctx, color, 0.12 * alpha)
            ctx.fill_preserve()
            rgba(ctx, color, alpha)
            ctx.set_line_width(2)
            ctx.stroke()
        _, th = text_size(ctx, label, size, font)
        text(ctx, label, x + pad, y + (h - th) / 2, size, font, WHITE if solid else color, alpha)
    return w


def check(ctx, cx, cy, s, color, alpha=1.0, width=5):
    if alpha <= 0:
        return
    ctx.save()
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.set_line_width(width)
    rgba(ctx, color, alpha)
    ctx.move_to(cx - s * 0.5, cy)
    ctx.line_to(cx - s * 0.12, cy + s * 0.38)
    ctx.line_to(cx + s * 0.55, cy - s * 0.42)
    ctx.stroke()
    ctx.restore()


def cross(ctx, cx, cy, s, color, alpha=1.0, width=5):
    if alpha <= 0:
        return
    ctx.save()
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_width(width)
    rgba(ctx, color, alpha)
    for sx in (-1, 1):
        ctx.move_to(cx - s * 0.4, cy - sx * s * 0.4)
        ctx.line_to(cx + s * 0.4, cy + sx * s * 0.4)
    ctx.stroke()
    ctx.restore()


def badge(ctx, cx, cy, r, color, alpha=1.0, mark="check"):
    """A filled disc with a white check or cross."""
    if alpha <= 0:
        return
    rgba(ctx, color, alpha)
    ctx.arc(cx, cy, r, 0, 2 * math.pi)
    ctx.fill()
    (check if mark == "check" else cross)(ctx, cx, cy + (r * 0.05 if mark == "check" else 0), r * 0.95, WHITE,
                                          alpha, max(3, r * 0.2))


def arrow(ctx, x0, y0, x1, y1, color, alpha=1.0, width=3, head=14):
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
    """Draw an image (or the crop (left, top, width, height) of it, in its own pixels) w wide with
    its top-left at (x, y). Returns the height drawn."""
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
    """A screenshot in a light browser window. Returns (height, to_screen): to_screen maps a point
    in the image's own pixels to the frame."""
    img = image(name)
    cl, ct, cw, ch = crop or (0, 0, img.get_width(), img.get_height())
    s = w / cw
    h, bar = ch * s, 46
    if alpha > 0:
        shadow(ctx, x, y, w, h + bar, 14, alpha, 1.4)
        rrect(ctx, x, y, w, h + bar, 14)
        rgba(ctx, rgb("#e9eef3"), alpha)
        ctx.fill()
        for i, c in enumerate((rgb("#f26b5e"), rgb("#f5bf4f"), rgb("#5fc454"))):
            rgba(ctx, c, alpha)
            ctx.arc(x + 26 + i * 22, y + bar / 2, 6.5, 0, 2 * math.pi)
            ctx.fill()
        rrect(ctx, x + 110, y + 9, w - 220, bar - 18, (bar - 18) / 2)
        rgba(ctx, WHITE, alpha)
        ctx.fill()
        text(ctx, esc(url), x + w / 2, y + 12, 18, "Roboto", MUTED, alpha, "center")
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
        rrect(ctx, x, y, w, h + bar, 14)
        rgba(ctx, LINE, alpha)
        ctx.set_line_width(1.5)
        ctx.stroke()

    def to_screen(px, py):
        return x + (px - cl) * s, y + bar + (py - ct) * s
    return h + bar, to_screen


def brain(ctx, name, x, y, w, alpha=1.0):
    return paste(ctx, f"brain_{name}_crop.png", x, y, w, alpha)


# --------------------------------------------------------------------------- #
# Page furniture
# --------------------------------------------------------------------------- #

SECTIONS = ["THE PROBLEM", "HOW IT WORKS", "WHY IT'S BETTER", "EVIDENCE", "GET STARTED"]
NAV_H = 84


def wordmark(ctx, x, y, size, alpha=1.0, color=WHITE, logo=True):
    """Compose's logo and a lowercase wordmark, as in its navbar. (x, y) is the top-left of the logo;
    size is the logo's diameter. Returns the total width."""
    if logo:
        paste(ctx, "logo_compose.png", x, y, size, alpha)
    tx = x + (size * 1.28 if logo else 0)
    tw, th = text_size(ctx, "synthesizer", size * 0.66, "Roboto Light")
    text(ctx, "synthesizer", tx, y + (size - th) / 2 - size * 0.02, size * 0.66, "Roboto Light", color, alpha)
    return tx - x + tw


def light_page(ctx, section=None):
    """The content background with a Compose-style navbar; `section` is highlighted in it."""
    rgba(ctx, PAPER)
    ctx.paint()
    rgba(ctx, BLUE)
    ctx.rectangle(0, 0, W, NAV_H)
    ctx.fill()
    wordmark(ctx, 80, 17, 50)
    x = W - 80
    for name in reversed(SECTIONS):
        on = name == section
        w, _ = text_size(ctx, spaced(esc(name), 1400), 19, "Roboto Medium")
        x -= w
        text(ctx, spaced(esc(name), 1400), x, 31, 19, "Roboto Medium", WHITE, 1.0 if on else 0.62)
        if on:
            rgba(ctx, ORANGE)
            ctx.rectangle(x, NAV_H - 6, w - 2, 6)
            ctx.fill()
        x -= 44


def blue_page(ctx, band=0):
    """The Compose hero: blue, with an optional navy band `band` pixels tall along the bottom."""
    g = cairo.LinearGradient(0, 0, 0, H)
    g.add_color_stop_rgb(0, *mix(BLUE, BLUE_L, 0.25))
    g.add_color_stop_rgb(1, *BLUE)
    ctx.set_source(g)
    ctx.paint()
    if band:
        rgba(ctx, NAVY)
        ctx.rectangle(0, H - band, W, band)
        ctx.fill()


def heading(ctx, s, t, t0=0.15, y=132, size=54, color=INK, width=1680):
    p = rise(t, t0, 0.6)
    return text(ctx, s, 120, y + 14 * (1 - p), size, "Roboto Medium", color, p, width=width)


def footer(ctx, s, alpha=1.0, color=DIM):
    """A source note, its last line 30 px above the bottom edge."""
    _, h = text_size(ctx, s, 19, "Roboto", 1680)
    text(ctx, s, 120, H - 30 - h, 19, "Roboto", color, alpha, width=1680)
