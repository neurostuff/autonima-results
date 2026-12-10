"""Brain surface renders for the Synthesizer video, from the emotion regulation example review.

    .venv-cbma/bin/python reports/synthesizer_video/render_brains.py

Synthesizer's own maps (the review behind the docs' example, ~/repos/cbma-workspaces/
interactive-records-er) are rendered exactly as the AutoNIMA explainer rendered the expert
reference and the keyword baseline, which prepare_assets.py copies: FDR-corrected z, z > 1.96,
vmax 5, YlOrRd, sampled on the fsaverage5 pial surface and shown on the inflated one.
Also writes assets/map_scores.json: Dice and Pearson r of each map against the expert map.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "paper"))
import make_er_surface_figure as er  # noqa: E402

OUT = HERE / "assets"
REVIEW = REPO.parent / "cbma-workspaces" / "interactive-records-er"
THRESHOLD, VMAX, CMAP = er.DICE_THRESHOLD, 5.0, "YlOrRd"
TARGETS = {"down_regulation": "decrease", "up_regulation": "increase"}   # review target -> expert map


def crop(path, pad=6):
    from PIL import Image
    img = Image.open(path)
    left, top, right, bottom = img.getchannel("A").getbbox()
    img.crop((max(left - pad, 0), max(top - pad, 0), min(right + pad, img.width),
              min(bottom + pad, img.height))).save(path.with_name(f"{path.stem}_crop.png"))
    path.unlink()


def main():
    from nilearn import datasets
    from nilearn.plotting import plot_surf_stat_map

    run, maps, baseline = er.resolve(list(TARGETS.values()), "best")
    scores = {"keyword_baseline_run": run, "threshold": THRESHOLD}
    for target, gold in TARGETS.items():
        expert = maps[gold]["expert"]
        mine = REVIEW / "results" / "meta" / target / er.MAP_NAME
        scores[target] = {
            "synthesizer": {"dice": round(er.similarity(expert, mine, "dice", THRESHOLD), 3),
                            "r": round(er.similarity(expert, mine, "r2", THRESHOLD) ** 0.5, 3)},
            "keyword": {"dice": round(er.similarity(expert, baseline, "dice", THRESHOLD), 3),
                        "r": round(er.similarity(expert, baseline, "r2", THRESHOLD) ** 0.5, 3)}}
        print(target, scores[target])
    OUT.mkdir(exist_ok=True)
    (OUT / "map_scores.json").write_text(json.dumps(scores, indent=1))
    fsavg = datasets.load_fsaverage("fsaverage5")
    mesh = fsavg["inflated"]
    bg = datasets.load_fsaverage_data(mesh="fsaverage5", data_type="sulcal", mesh_type="inflated")
    for target in TARGETS:
        surf = er.project_to_surface(REVIEW / "results" / "meta" / target / er.MAP_NAME, fsavg, "pial")
        for view in ("lateral", "medial"):
            fig = plt.figure(figsize=(4.2, 3.2), dpi=220)
            ax = fig.add_axes([0, 0, 1, 1], projection="3d")
            plot_surf_stat_map(mesh.parts["left"], surf["left"], hemi="left", view=view,
                               bg_map=bg.data.parts["left"], bg_on_data=True, threshold=THRESHOLD,
                               vmax=VMAX, cmap=CMAP, colorbar=False, axes=ax, figure=fig,
                               engine="matplotlib")
            ax.set_axis_off()
            ax.set_box_aspect(None, zoom=1.45)
            name = OUT / f"brain_synthesizer_{target}_{view}.png"
            fig.savefig(name, transparent=True)
            plt.close(fig)
            crop(name)
            print("wrote", name.stem + "_crop.png")


if __name__ == "__main__":
    main()
