"""Static assets for the Synthesizer intro video: logos, screenshots, benchmark points.

    python3 reports/synthesizer_video/prepare_assets.py

Everything is copied or derived from local checkouts (paths below); nothing is downloaded.
Brain renders come from render_brains.py and site captures from capture_sites.py.
"""
import csv
import shutil
from pathlib import Path

import numpy as np  # noqa: F401  (means below)
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
OUT = HERE / "assets"
REPOS = HERE.parents[2]
COMPOSE = REPOS / "neurostore" / "compose" / "neurosynth-frontend"
SYNTH = REPOS / "autonima-skills"                    # the neurostuff/synthesizer checkout
PAPER = REPOS / "autonima-paper"                     # frozen paper tables (v1.0)
OLD = HERE.parent / "explainer_video" / "assets"     # the AutoNIMA explainer's renders and captures

def crisp_logo(src: Path, dst: Path, size=256):
    """Compose's navbar logo exists only at 113 px (public/static/synth.png). Enlarge it a little
    over 2x with a light sharpen, and redraw the white disc's edge so it stays clean. The video
    never shows it larger than this; a vector original would be better for a final cut."""
    img = Image.open(src).convert("RGBA").resize((size, size), Image.BICUBIC)
    img = img.filter(ImageFilter.UnsharpMask(radius=2, percent=90, threshold=2))
    disc = Image.new("L", (size * 4, size * 4), 0)
    ImageDraw.Draw(disc).ellipse((4, 4, size * 4 - 5, size * 4 - 5), fill=255)
    white = Image.new("RGBA", (size, size), (255, 255, 255, 255))
    white.alpha_composite(img)
    white.putalpha(disc.resize((size, size), Image.LANCZOS))
    white.save(dst)


def shrink(src: Path, dst: Path, width: int):
    img = Image.open(src).convert("RGBA")
    if img.width > width:
        img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
    img.save(dst)


def main():
    OUT.mkdir(exist_ok=True)
    crisp_logo(COMPOSE / "public" / "static" / "synth.png", OUT / "logo_compose.png")
    shrink(COMPOSE / "src" / "assets" / "images" / "logo.png", OUT / "logo_neurosynth.png", 600)
    shrink(SYNTH / ".claude-plugin" / "icon.png", OUT / "icon_synthesizer.png", 512)
    # Screenshots from the Synthesizer docs (emotion regulation example review).
    for name in ("agent-chat", "review-page-decision", "results-overlay", "results-report",
                 "review-page-overview"):
        shrink(SYNTH / "docs" / "assets" / f"{name}.png", OUT / f"docs_{name}.png", 2400)
    # Expert-reference and keyword-baseline surface renders, and the Compose captures.
    for name in ("brain_reference_decrease_lateral_crop.png", "brain_reference_decrease_medial_crop.png",
                 "brain_baseline_all_lateral_crop.png", "brain_baseline_all_medial_crop.png",
                 "compose_home.png", "compose_search.png", "compose_study.png"):
        if (OLD / name).exists() and not (OUT / name).exists():
            shutil.copy(OLD / name, OUT / name)
    # Fig. 4 of the manuscript: each benchmark meta-analysis, pipeline against search-only baseline.
    rows = list(csv.DictReader(open(PAPER / "reports" / "cross_project_best_baseline.csv")))
    with open(OUT / "fig4_points.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["project", "contrast", "pipeline_r2", "baseline_r2"])
        for r in rows:
            w.writerow([r["project"], r["manual_annotation"], r["autonima"], r["best_available"]])
    ahead = sum(float(r["autonima"]) > float(r["best_available"]) for r in rows)
    print(f"fig4: {len(rows)} meta-analyses over {len({r['project'] for r in rows})} reviews, {ahead} ahead; "
          f"mean r2 {np.mean([float(r['autonima']) for r in rows]):.3f} vs "
          f"{np.mean([float(r['best_available']) for r in rows]):.3f}")


if __name__ == "__main__":
    main()
