"""One figure. a: the planned score, by number of checks; b: the same score by map size; c: the planned score against one with no shared papers.
Needs 05, 06, 10, 15. -> figures/audit_budget.png"""
import pickle
import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, auditlib as al
src = open(al.HERE / "06_summary.py").read(); ns = dict(np=np, rng=np.random.default_rng(0), B=10000); exec(src[src.index("def boot("):src.index("def load(")], ns); boot = ns["boot"]
H = pd.read_csv(al.BET / "tables/headline.csv"); H = H[(H.tier == "initial") & (H.level == "study") & (H.scenario == "lenient")]
S = pd.read_csv(al.BET / "tables/share_initial_study_lenient.csv"); R = pd.read_csv(al.BET / "tables/robustness.csv"); X = pd.read_csv(al.BET / "tables/disjoint_initial.csv")
INK, MUTE, BLUE, ORANGE, PURPLE, GREY = "#22262b", "#6b7280", "#1f5fa8", "#c2570c", "#7a4fa3", "#9ca3af"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTE, "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(14.2, 4.3), gridspec_kw=dict(width_ratios=[1.35, 1, 1.25], wspace=.3)); T = lambda a, s: a.set_title(s, loc="left", fontsize=10, color=INK, weight="bold")
for s, lab, c, ls, x, y in (("oracle", "best possible (knows the answers)", GREY, "--", 38, 1.31), ("infl_x_p", "influence x\nchance of error", BLUE, "-", 42, .245), ("foci", "most foci first", ORANGE, "-", 66, .62), ("lowconf", "lowest stated confidence", PURPLE, "-", 45, -.015), ("random", "random", "#4b5563", ":", 87, .245)):
    h = H[H.strategy == s].sort_values("k"); k = np.r_[0, h.k]; ax[0].plot(k, np.r_[0, h.share], color=c, ls=ls, lw=2); ax[0].text(x, y, lab, color=MUTE if s == "oracle" else c, fontsize=8.5, va="center")
    if s == "infl_x_p": ax[0].fill_between(k, np.r_[0, h.lo], np.r_[0, h.hi], color=c, alpha=.12, lw=0)
ax[0].axhline(1, color=MUTE, lw=.6); ax[0].text(99, 1.03, "checking everything", fontsize=7.5, color=MUTE, ha="right"); ax[0].plot([20, 20], [-.06, .9], color=MUTE, lw=.6, ls=":")
ax[0].set(xlabel="study decisions checked", ylabel="share of the full audit's gain in r2", ylim=(-.06, 1.38), xlim=(0, 100)); T(ax[0], "a  By the planned score, 20 checks buy a quarter")
r = R[(R.tier == "initial") & (R.scenario == "lenient")].set_index("subset"); cur = pickle.load(open(al.BET / "work/curves_initial_study_lenient.pkl", "rb"))
for s, c, off in (("foci", ORANGE, .97), ("infl_x_p", BLUE, 1.03)):
    D = S[(S.k == 20) & (S.strategy == s) & (S.avail >= .02)]; ax[1].scatter([cur[p, q]["n_in"] * off for p, q in zip(D.project, D.column)], D.share, s=24, color=c, alpha=.75, lw=0)
ax[1].axhline(0, color=MUTE, lw=.6); ax[1].axvline(40, color=MUTE, lw=.6, ls=":"); ax[1].set(xscale="log", xlabel="studies now in the map (log scale)", ylabel="share captured by 20 checks", ylim=(-.45, 1.15)); ax[1].set_xticks([10, 20, 40, 100, 200], ["10", "20", "40", "100", "200"]); ax[1].minorticks_off()
for q, x, y, sub in (("up to 40 studies", 6.5, -.2, "maps of <=40 studies"), ("over 40 studies", 48, .82, "maps of >40 studies")):
    ax[1].text(x, y, q, fontsize=8.5, color=INK); ax[1].text(x, y - .09, f"influence x P: {r.share[sub]:.0%}", fontsize=8.5, color=BLUE); ax[1].text(x, y - .18, f"most foci: {r.share_foci[sub]:.0%}", fontsize=8.5, color=ORANGE)
T(ax[1], "b  Only small maps move much")
one = S.drop_duplicates(["project", "column"]); g = lambda s: S[(S.k == 20) & (S.strategy == s)]
rows = [("check everything", one.avail, one.project, X.full - X.before), ("20 checks, influence x P(error)", g("infl_x_p").gain, g("infl_x_p").project, X.infl_x_p_20 - X.before), ("20 checks, most foci", g("foci").gain, g("foci").project, X.foci_20 - X.before)]
for i, (lab, planned, pp, dis) in enumerate(rows):
    ax[2].text(-.33, -i + .37, lab, fontsize=9, color=INK, va="center")
    for v, p, c, dy in ((planned, pp, GREY, .14), (dis, X.project, BLUE, -.14)):
        lo, hi = boot(v, p.tolist()); ax[2].plot([lo, hi], [-i + dy] * 2, color=c, lw=2); ax[2].plot(v.mean(), -i + dy, "o", color=c, ms=7); ax[2].text(*((hi + .012, -i + dy) if dy > 0 else (lo - .012, -i + dy)), f"{v.mean():+.2f}", va="center", ha="left" if dy > 0 else "right", fontsize=8.5, color=INK)
[ax[2].plot([0, 0], [-i - .27, -i + .25], color=MUTE, lw=.9, zorder=0) for i in range(3)]; ax[2].set_yticks([]); ax[2].spines["left"].set_visible(False); ax[2].set(xlabel="change in r2 to the expert map", xlim=(-.33, .42), ylim=(-2.95, .55))
ax[2].text(-.33, -2.62, "against the full expert map (as planned)", color=MUTE, fontsize=8.5); ax[2].text(-.33, -2.8, "against expert papers kept out of both sides", color=BLUE, fontsize=8.5)
T(ax[2], "c  With no shared papers, the gain is gone")
fig.text(.09, -.05, "First-pass (initial) runs of nine reviews. a, b: 27 maps with something to gain by the planned score. c: 31 maps. Bands and bars: 95% intervals, resampling reviews.", fontsize=8, color=MUTE)
fig.savefig(al.BET / "figures/audit_budget.png", dpi=170, bbox_inches="tight", facecolor="white")
