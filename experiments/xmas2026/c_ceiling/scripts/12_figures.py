"""figures/fig1_ceiling.png (main), fig2_limits.png, fig3_saturation.png, fig4_robustness_map.png; arguments: figure numbers"""
import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np, pandas as pd
import core as c

INK, MUTE, GRID, BLUE, ORANGE, AQUA, BAND = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230", "#00b894", "#d3d6da"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})
NICE = {"1_reward_neutral_2020_wbonly": "cue reactivity: all rewards", "2_drug_neutral_2020_wbonly": "cue reactivity: drug", "3_natural_neutral_2020_wbonly": "cue reactivity: natural reward", "adm_july2019": "decisions: ambiguous",
        "rdm_july2019": "decisions: risky", "perceptual_dm_july2019": "decisions: perceptual", "decrease": "emotion regulation: decrease", "increase": "emotion regulation: increase", "maintain": "emotion regulation: maintain",
        "all": "executive function: all", "working_memory": "executive function: working memory", "inhibition": "executive function: inhibition", "flexibility": "executive function: flexibility",
        "global_calculationandvisuospatialandword_mni_final": "problem solving: all", "calculation_mni_final": "problem solving: calculation", "wordproblems_mni_final": "problem solving: word problems",
        "visuospatialreasoning_mni_final": "problem solving: visuospatial", "demand_mni_final": "problem solving: demand", "affiliation_merged": "social: affiliation", "self_merged": "social: self", "others_merged": "social: others",
        "soccomm_merged": "social: communication", "all_merged": "social: all", "nonptsdgtptsd_merged": "gray matter: PTSD", "all_drug_classes": "gray matter: all drugs", "alcohol": "gray matter: alcohol", "nicotine": "gray matter: smoking"}
which = sys.argv[1:] or ["1", "2", "3", "4"]
D = pd.read_csv(c.BET / "tables/ceiling.csv"); S2 = pd.read_csv(c.BET / "tables/second_teams.csv"); P = json.loads((c.BET / "tables/pooled.json").read_text())

if "1" in which:
    d = D.sort_values("C").reset_index(drop=True); hum = S2[S2.comparison == "second human team vs benchmark"].set_index("target")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.2, 7.6), gridspec_kw=dict(width_ratios=[1.5, 1], wspace=.17))
    for i, r in d.iterrows():
        a.plot([r.C_k0, r.C], [i, i], color=BAND, lw=7, solid_capstyle="butt", zorder=1)
        lo, hi = np.exp(np.log(r.C) - 1.96 * r.se_logC), min(np.exp(np.log(r.C) + 1.96 * r.se_logC), 1)
        a.plot([lo, hi], [i, i], color=INK, lw=.8, zorder=2); a.plot([r.C, r.C], [i - .33, i + .33], color=INK, lw=2, zorder=3)
        a.plot(r.r2_wrong_target, i, "x", color=MUTE, ms=4, mew=1, zorder=2)
        a.plot(r.r2_obs, i, "o", color=BLUE, ms=7.5, mec="white", mew=1.2, zorder=4)
    a.set_yticks(range(len(d))); a.set_yticklabels([f"{NICE[t]}  ({n})" for t, n in zip(d.target, d.n_expert)], fontsize=8.3); a.tick_params(length=0); a.set_ylim(-.7, len(d) - .3)
    a.set_xlim(0, 1); a.grid(axis="x", color=GRID, lw=.7); a.set_axisbelow(True); a.set_xlabel("r² with the expert map (raw z, in brain)")
    a.set_title("Pipeline against the ceiling, per target (expert papers)")
    h = [plt.Line2D([], [], marker="o", color="w", mfc=BLUE, ms=8), plt.Line2D([], [], color=INK, lw=2), plt.Line2D([], [], color=BAND, lw=7), plt.Line2D([], [], marker="D", color="w", mfc=ORANGE, ms=7), plt.Line2D([], [], marker="x", color="w", mec=MUTE, ms=5)]
    fig.legend(h, ["pipeline, observed", "ceiling at the pipeline's overlap (95% interval)", "down to the ceiling if no papers were shared", "second human meta-analysis of the same question, observed", "wrong-topic expert maps, mean"], loc="lower center", ncol=3, frameon=False, fontsize=8.6, bbox_to_anchor=(.5, -.035))
    cv = pd.read_csv(c.BET / "tables/ceiling_vs_overlap.csv"); q = cv[cv.n2 == "same size as the expert set"]
    b.fill_between(q.f, q.q25, q.q75, color=BAND, alpha=.55, lw=0); b.plot(q.f, q["mean"], color=INK, lw=2)
    b.scatter(D.f, D.r2_obs, s=26, color=BLUE, alpha=.45, lw=0); b.plot(D.f.mean(), D.r2_obs.mean(), "o", color=BLUE, ms=11, mec="white", mew=1.5)
    b.annotate(f"pipeline, mean of 27\n(overlap {D.f.mean():.2f}, r² {D.r2_obs.mean():.2f})", (D.f.mean(), D.r2_obs.mean()), xytext=(.70, .52), fontsize=8.4, color=INK, va="center", arrowprops=dict(arrowstyle="-", color=MUTE, lw=.8, shrinkB=7))
    hh = S2[S2.comparison == "second human team vs benchmark"].set_index("pair"); hf = hh.shared / hh.n_expert
    b.scatter(hf, hh.r2_obs, marker="D", s=48, color=ORANGE, edgecolor="white", lw=1.2, zorder=5)
    for k, t, xy, ha in (("owen2005_nback", "n-back (2005) vs\nworking memory (2012)", (.02, .86), "left"), ("sutherland2016_smoking", "smoking, 2016 vs 2022", (.985, .225), "right"), ("morawetz2020_maintain", "emotion regulation, 2020 vs 2022,\nsame lead author", (.02, .955), "left")):
        b.annotate(t, (hf[k], hh.r2_obs[k]), xytext=xy, fontsize=8.4, color=INK, ha=ha, va="center", arrowprops=dict(arrowstyle="-", color=MUTE, lw=.8, shrinkB=5))
    b.annotate("a review sharing no papers", (0.004, float(q["mean"].iloc[0])), xytext=(.03, .13), fontsize=8.4, color=INK, va="center", arrowprops=dict(arrowstyle="-", color=MUTE, lw=.8, shrinkB=2))
    b.annotate("expected (mean, IQR)", (.80, float(np.interp(.8, q.f, q["mean"]))), xytext=(.36, .30), fontsize=8.4, color=INK, va="center", arrowprops=dict(arrowstyle="-", color=MUTE, lw=.8, shrinkB=2)) if False else None
    b.set_xlim(0, 1.01); b.set_ylim(0, 1.01); b.grid(color=GRID, lw=.7); b.set_axisbelow(True); b.tick_params(length=0); b.set_xlabel("share of the expert's papers that the second review also used"); b.set_ylabel("r² with the expert map")
    b.set_title("Expected r² against papers shared (line: mean, band: IQR)")
    v = P["NP_pooled"]
    fig.suptitle(f"The pipeline reaches {v['value']:.0%} (95% CI {v['ci95'][0]:.0%} to {v['ci95'][1]:.0%}) of what a second expert review with the same overlap would", x=.012, y=.965, ha="left", fontsize=13, fontweight="bold")
    fig.subplots_adjust(left=.245, right=.985, top=.885, bottom=.115); fig.savefig(c.BET / "figures/fig1_ceiling.png", dpi=170, bbox_inches="tight"); plt.close(fig)

if "2" in which:
    S = json.loads((c.BET / "tables/sensitivity.json").read_text()); R = json.loads((c.BET / "tables/arms_pooled.json").read_text()); v = lambda k: (P[k]["value"], *P[k]["ci95"])
    rows = [("Ceiling: no credit for shared papers", *v("NP_vs_ceiling_k0"), MUTE), ("MAIN ceiling: shared papers coded as the expert did", *v("NP_pooled"), BLUE), ("Main ceiling, corrected for its 2% bias", *R["NP_divided_by_synthetic_second_team"], MUTE),
            ("Main ceiling, given the papers actually shared", S["NP_given_actual_shared_papers"], S["NP_given_actual_shared_papers_lo"], S["NP_given_actual_shared_papers_hi"], MUTE),
            ("Ceiling: added papers redrawn from the expert's own", *v("NP_vs_bootstrap_ceiling"), MUTE), ("Ceiling: a review sharing 75% of the expert's papers", S["NP_if_overlap_had_been_75pct"], S["NP_if_overlap_had_been_75pct_lo"], S["NP_if_overlap_had_been_75pct_hi"], MUTE),
            ("Control: search only, no screening", R["baseline"]["NP"], *R["baseline"]["ci95"], ORANGE), ("Control: expert maps of other topics", *v("NP_wrong_target"), ORANGE)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=.2))
    a.axvspan(.8, .9, color=GRID, zorder=0, lw=0); a.axvline(1, color=MUTE, lw=.8, ls="--")
    for i, (n, x, lo, hi, col) in enumerate(rows[::-1]):
        a.plot([lo, hi], [i, i], color=INK, lw=.9); a.plot(x, i, "o", color=col, ms=8, mec="white", mew=1.2); a.text(1.73, i, f"{x:.2f}", va="center", fontsize=8.6)
    a.set_yticks(range(len(rows))); a.set_yticklabels([r[0] for r in rows[::-1]], fontsize=8.6); a.tick_params(length=0); a.set_xlim(0, 1.85); a.set_ylim(-.6, len(rows) - .2); a.grid(axis="x", color=GRID, lw=.7); a.set_axisbelow(True)
    a.text(.79, len(rows) - .5, "inconclusive zone", ha="right", fontsize=7.8, color=MUTE); a.set_xlabel("observed r² / ceiling r² (mean over targets, 95% interval)"); a.set_title("The score depends on which ceiling is used")
    k = pd.read_csv(c.BET / "tables/check_design.csv"); w = k.pivot_table(index=["project", "target"], columns="contamination", values="r2_direct"); w = w.div(w[0.0], axis=0); x = w.columns.to_numpy(float) * 100; y = np.array(list(P["contamination_curve_scaled_design"].values()))
    b.fill_between(x, w.quantile(.25), w.quantile(.75), color=BAND, alpha=.55, lw=0); b.plot(x, y, "o-", color=INK, lw=2, ms=6, mec="white", mew=1); np_, lo, hi = v("NP_pooled"); q = R["contamination_equivalent"]
    b.axhspan(lo, hi, color=BLUE, alpha=.10, lw=0); b.axhline(np_, color=BLUE, lw=1.6); e = 100 * q["at NP"]; b.plot([e, e], [0, np_], color=BLUE, lw=1, ls=":"); b.plot(e, np_, "o", color=BLUE, ms=9, mec="white", mew=1.3, zorder=5)
    b.text(2, np_ - .018, f"pipeline: {np_:.2f} (band: 95% interval)", fontsize=8.4, va="top"); b.text(e + 1.5, .54, f"{e:.0f}% (interval\n{100 * q['at upper bound']:.0f} to {100 * q['at lower bound']:.0f}%)", fontsize=8.4)
    b.set_xlim(0, 100); b.set_ylim(.5, 1.03); b.set_xlabel("share of a second review's added papers that are off-topic (%)"); b.set_ylabel("r² relative to an all-relevant review"); b.grid(color=GRID, lw=.7); b.set_axisbelow(True); b.set_title("The score is a weak test of relevance")
    fig.savefig(c.BET / "figures/fig2_limits.png", dpi=170, bbox_inches="tight"); plt.close(fig)

if "3" in which:
    s = pd.read_csv(c.BET / "tables/saturation.csv"); R = pd.read_csv(c.BET / "tables/reliability_prediction.csv"); cu = pd.read_csv(c.BET / "tables/saturation_curves.csv")
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.3), gridspec_kw=dict(wspace=.28))
    n = np.arange(5, 301)
    vb = s.project.str.startswith("vbm")
    for r, v in zip(s.itertuples(), vb): ax[0].plot(n, (n * r.theta / (1 + n * r.theta)) ** 2, color=ORANGE if v else BLUE, lw=1, alpha=.55)
    m = s.theta.median(); ax[0].plot(n, (n * m / (1 + n * m)) ** 2, color=INK, lw=2.4); ax[0].axhline(.5, color=MUTE, lw=.8, ls=(0, (4, 3)))
    ax[0].plot(s.n, s.r2_independent_same_size, ".", color=INK, ms=4); ax[0].set_xscale("log"); ax[0].set_xticks([5, 10, 20, 50, 100, 200, 300]); ax[0].set_xticklabels([5, 10, 20, 50, 100, 200, 300]); ax[0].minorticks_off()
    ax[0].set_xlabel("papers in each review (log scale)"); ax[0].set_ylabel("expected r² between two independent reviews"); ax[0].set_ylim(0, 1); ax[0].set_title("Agreement of independent reviews")
    ax[0].legend([plt.Line2D([], [], color=BLUE), plt.Line2D([], [], color=ORANGE), plt.Line2D([], [], color=INK, lw=2.4), plt.Line2D([], [], color=INK, marker=".", lw=0)], ["functional targets", "gray-matter targets", "median target", "size of the real review"], frameon=False, fontsize=8, loc="upper left")
    ax[1].plot([5, 260], [5 * .9, 260 * .9], color=GRID, lw=0); ax[1].plot([0, 240], [0, 240], color=MUTE, lw=.8, ls=(0, (4, 3)))
    ax[1].scatter(s.n, s.n90_year_order, color=BLUE, s=34, edgecolor="white", lw=1, zorder=3); ax[1].scatter(s.n, s.n90_random_median, facecolor="none", edgecolor=INK, s=34, lw=1, zorder=2)
    ax[1].legend([plt.Line2D([], [], marker="o", color="w", mfc=BLUE, ms=7), plt.Line2D([], [], marker="o", color="w", mfc="none", mec=INK, ms=7)], ["publication order", "random order (median)"], frameon=False, fontsize=8, loc="upper left")
    ax[1].text(196, 214, "all papers", fontsize=8, color=MUTE, rotation=38); ax[1].set_xlabel("papers in the final review"); ax[1].set_ylabel("papers needed for r² ≥ 0.9 to the final map"); ax[1].set_title("When the map stops changing")
    g = R.groupby(["project", "target", "n0"]).mean(numeric_only=True).reset_index()
    ax[2].plot([0, 1], [0, 1], color=MUTE, lw=.8, ls=(0, (4, 3))); ax[2].scatter(g.pred_n_only, g.actual_r2, s=24, facecolor="none", edgecolor=ORANGE, lw=1.2); ax[2].scatter(g.pred_split_half, g.actual_r2, s=26, color=BLUE, edgecolor="white", lw=.8, zorder=3)
    ax[2].set_xlim(0, .85); ax[2].set_ylim(0, .85); ax[2].set_xlabel("predicted r² with an independent review"); ax[2].set_ylabel("actual r² with an independent review"); ax[2].set_title("Predicting reproducibility from one review")
    ax[2].legend([plt.Line2D([], [], marker="o", color="w", mfc=BLUE, ms=7), plt.Line2D([], [], marker="o", color="w", mfc="none", mec=ORANGE, ms=7)], ["from the review's own split halves", "from the number of papers only"], frameon=False, fontsize=8, loc="upper left")
    for x in ax: x.grid(color=GRID, lw=.6); x.set_axisbelow(True); x.tick_params(length=0)
    fig.savefig(c.BET / "figures/fig3_saturation.png", dpi=170, bbox_inches="tight"); plt.close(fig)

if "4" in which:
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from nilearn import datasets, image
    M = pd.read_csv(c.BET / "tables/multiverse.csv"); w = M[(M.expert_sig >= 5000) & (M.n_runs >= 7)].copy()
    w["d"] = (w.robust - M[M.expert_sig > 0].robust.median()).abs(); e = w.sort_values(["d", "n_runs"], ascending=[True, False]).iloc[0]     # the target closest to the median robust share among maps large enough to see, not the prettiest
    z = np.load(c.BET / f"work/multiverse_{e.project}__{e.target}.npz"); share, ex = z["share"], z["expert"]
    lab = np.zeros(share.size, int); lab[(share >= .9) & ~ex] = 4; lab[ex & (share >= .9)] = 1; lab[ex & (share < .9) & (share >= .5)] = 2; lab[ex & (share < .5)] = 3
    mask = nib.load(c.ROOT / "reports/brain_mask_mni152_2mm.nii.gz"); mk = np.asarray(mask.dataobj) > 0; vol = np.zeros(mk.shape); vol[mk] = lab
    bg = image.resample_to_img(datasets.load_mni152_template(resolution=2), mask, force_resample=True, copy_header=True).get_fdata()
    cols = [BLUE, "#a9cbf3", ORANGE, AQUA]; zs = [-24, -12, 0, 12, 24, 36, 48, 60]
    fig, ax = plt.subplots(2, 4, figsize=(11, 6.6), gridspec_kw=dict(wspace=.02, hspace=.08))
    for x, zz in zip(ax.ravel(), zs):
        k = int(round((zz - mask.affine[2, 3]) / mask.affine[2, 2])); x.imshow(np.where(mk[:, :, k], bg[:, :, k], np.nan).T, origin="lower", cmap="gray", alpha=.75); sl = vol[:, :, k].T
        x.imshow(np.ma.masked_where(sl == 0, sl), origin="lower", cmap=ListedColormap(cols), vmin=.5, vmax=4.5, alpha=.85, interpolation="nearest"); x.set_axis_off(); x.text(.03, .03, f"z = {zz}", transform=x.transAxes, fontsize=8, color=MUTE)
        if mask.affine[0, 0] < 0: x.invert_xaxis()
        x.text(.0, .95, "L" if x is ax[0, 0] else "", transform=x.transAxes, fontsize=8, color=MUTE)
    fig.legend(handles=[Patch(color=q) for q in cols], labels=[f"expert, robust: in ≥ 90% of runs ({e.robust:.0%} of the expert's voxels)", f"expert, in 50 to 90% of runs ({e.middle:.0%})", f"expert, fragile: in < 50% of runs ({e.fragile:.0%})", f"not in the expert map, but in ≥ 90% of runs ({e.robust_not_expert_vs_robust:.0%} of all robust voxels)"], loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(.5, -.01))
    fig.suptitle(f"Which expert findings survive {int(e.n_runs)} defensible runs?  {NICE[e.target].capitalize()}", x=.07, ha="left", fontsize=12.5, fontweight="bold", y=.955); fig.subplots_adjust(left=.02, right=.98, top=.9, bottom=.12)
    fig.savefig(c.BET / "figures/fig4_robustness_map.png", dpi=170, bbox_inches="tight"); print("example:", e.project, e.target)
