"""Figures for the December 2026 pre-registered follow-up runs.
Reads pr2_*.json and pr3_*.json from the folder given as argv[1] (default: this
folder) and writes PNGs to <folder>/figures/. No simulation is run here."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm, linregress

SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(SRC, "figures")
os.makedirs(OUT, exist_ok=True)
A = 0.05
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans", "savefig.dpi": 220})


def load(name):
    return json.load(open(os.path.join(SRC, name + ".json")))


def stouffer(ps, n):
    p = np.minimum(np.asarray(ps, float), n / (n + 1.0))
    return norm.sf(norm.isf(p).sum() / np.sqrt(len(p)))


def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); out = np.empty(len(ps)); run = 0.0
    for r, j in enumerate(o):
        run = max(run, min(1.0, (len(ps) - r) * ps[j])); out[j] = run
    return out


def present(d, key="tau", vals=None):
    vals = vals or d[key]
    n = d["n_surr"]
    gs = [[r for r in d["runs"] if r[key] == v] for v in vals]
    pj = holm([stouffer([r["p_jit"] for r in g], n) for g in gs])
    ps = holm([stouffer([r["p_shift"] for r in g], n) for g in gs])
    ok = [sum(bool(r["band_edge"]) for r in g) <= len(g) / 2 for g in gs]
    return {v: bool(a < A and b < A and c) for v, a, b, c in zip(vals, pj, ps, ok)}, pj, ps


def tau_axis(ax, taus):
    ax.set_xscale("log"); ax.set_xticks(taus); ax.set_xticklabels([str(t) for t in taus])
    ax.minorticks_off(); ax.set_xlim(taus[0] * 0.85, taus[-1] * 1.18)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)


# ------------------------------------------------------------------ figure 1
def fig_knockout():
    conds = [("pr3_none", "intact", "#257de0", "o"),
             ("pr3_ii", "I→I removed", "#f47230", "s"),
             ("pr3_ei", "E→I removed", "#00b894", "^"),
             ("pr3_ei_poisson", "E→I removed + Poisson input", "#f2a600", "D"),
             ("pr3_ei_current", "E→I removed + raised current", "#ee7fac", "v")]
    D = {k: load(k) for k, *_ in conds}
    taus = D["pr3_none"]["tau"]
    fig, axs = plt.subplots(1, 3, figsize=(12.4, 4.0), gridspec_kw={"width_ratios": [1.45, 1, 1]})
    for k, lab, col, mk in conds:
        d = D[k]; pres, _, _ = present(d)
        med, re, ri = [], [], []
        for t in taus:
            g = [r for r in d["runs"] if r["tau"] == t]
            m = [r["obs_db"] - r["shift_null"] for r in g]
            axs[0].plot([t] * len(m), m, ls="", marker=mk, ms=2.6, color=col, alpha=0.35, zorder=2)
            med.append(np.median(m)); re.append(np.median([r["rate_e"] for r in g]))
            ri.append(np.median([r["rate_i"] for r in g]))
        axs[0].plot(taus, med, color=col, lw=2, zorder=3)
        for t, m in zip(taus, med):
            axs[0].plot(t, m, marker=mk, ms=7.5, mec=col, mew=1.6, color=col if pres[t] else "white", zorder=4)
        for ax, y in ((axs[1], re), (axs[2], ri)):
            ax.plot(taus, y, color=col, lw=2, marker=mk, ms=5.5, mec="white", mew=0.8, label=lab)
    axs[0].axhline(0, color=INK2, lw=0.9, ls=(0, (4, 3)))
    axs[0].set_ylabel("peak margin (dB)\npeak prominence − mean of shift null")
    axs[0].set_title("a  Pyramidal spectral peak prominence", loc="left", fontsize=10, fontweight="bold")
    axs[1].set_title("b  Pyramidal rate", loc="left", fontsize=10, fontweight="bold")
    axs[2].set_title("c  Interneuron rate", loc="left", fontsize=10, fontweight="bold")
    for ax in axs:
        tau_axis(ax, taus); ax.set_xlabel("τ_GABA (ms)")
    for ax in axs[1:]:
        ax.set_yscale("log"); ax.set_ylabel("median rate (Hz)")
        ax.set_yticks([0.2, 0.5, 1, 2, 5, 10, 20, 50]); ax.set_yticklabels(["0.2", "0.5", "1", "2", "5", "10", "20", "50"])
        ax.minorticks_off(); ax.set_xticks(taus); ax.set_xticklabels([str(t) for t in taus])
    from matplotlib.lines import Line2D
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.045))
    h2 = [Line2D([], [], marker="o", ls="", ms=7, mec=INK2, color=INK2),
          Line2D([], [], marker="o", ls="", ms=7, mec=INK2, mew=1.4, color="white")]
    fig.legend(h2, ["panel a, filled: peak present (both nulls, Holm p < .05)", "open: not present"],
               loc="lower center", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.015))
    fig.text(0.006, 0.995, "Seeds 400–404, five per point; small markers are single seeds, lines are medians. Band 20–90 Hz, 2000 surrogates per null.",
             va="top", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.11, 1, 0.965))
    fig.savefig(os.path.join(OUT, "fig_knockout_controls.png")); plt.close(fig)


# ------------------------------------------------------------------ figure 2
def fig_jobb():
    conds = [("pr2_none", "320+80", "#257de0", "o"),
             ("pr2_small_base", "80+20, base probabilities", "#f47230", "s"),
             ("pr2_small_cv", "80+20, CV-matched", "#00b894", "^")]
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    taus = load("pr2_none")["tau"]; xs = np.array([taus[0], taus[-1]], float)
    for k, lab, col, mk in conds:
        d = load(k); pres, _, _ = present(d)
        per = [1000.0 / np.median([r["fpk"] for r in d["runs"] if r["tau"] == t]) for t in taus]
        reg = linregress(taus, per)
        pt = "p < .001" if reg.pvalue < 0.001 else f"p = {reg.pvalue:.2f}"
        ax.plot(xs, reg.intercept + reg.slope * xs, color=col, lw=2,
                ls="-" if reg.pvalue < A else (0, (4, 3)), zorder=2)
        for t, p in zip(taus, per):
            ax.plot(t, p, marker=mk, ms=7.5, mec=col, mew=1.6, color=col if pres[t] else "white", zorder=3)
        ax.plot([], [], color=col, marker=mk, lw=2, ms=6.5,
                label=f"{lab}: slope {reg.slope:+.2f} ± {reg.stderr:.2f} ms/ms, {pt}; peak at {sum(pres.values())}/8")
        print(k, f"slope {reg.slope:+.3f} se {reg.stderr:.3f} p {reg.pvalue:.5f} present {sum(pres.values())}")
    ax.set_xticks(taus); ax.set_xlim(0.5, 25.5); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_xlabel("τ_GABA (ms)"); ax.set_ylabel("period of the median peak (ms)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Period versus inhibitory decay", loc="left", fontsize=10, fontweight="bold")
    fig.text(0.012, 0.012, "Seeds 300–304. Filled: peak present (both nulls); open: not present. Dashed line: slope not significant.",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(os.path.join(OUT, "fig_period_vs_tau.png")); plt.close(fig)


# ------------------------------------------------------------------ figure 3
def fig_table2():
    d = load("pr2_table2"); cs = d["conditions"]
    pres, pj, ps = present(d, "condition", cs)
    fig, ax = plt.subplots(figsize=(9.4, 3.4)); col = "#257de0"
    for i, c in enumerate(cs):
        m = [r["obs_db"] - r["shift_null"] for r in d["runs"] if r["condition"] == c]
        y = len(cs) - 1 - i
        ax.plot(m, [y] * len(m), ls="", marker="o", ms=5, color=col, alpha=0.4, zorder=2)
        ax.plot(np.median(m), y, marker="D", ms=8.5, mec="white", mew=1.2, color=col, zorder=3)
        ax.text(1.02, y, f"jitter {pj[i]:.0e}   shift {ps[i]:.0e}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=8, color=INK2)
        print(c, f"median margin {np.median(m):.2f} pj {pj[i]:.2e} ps {ps[i]:.2e} present {pres[c]}")
    ax.text(1.02, len(cs) - 0.35, "Holm-corrected p", transform=ax.get_yaxis_transform(), fontsize=8, color=INK)
    ax.axvline(0, color=INK2, lw=0.9, ls=(0, (4, 3)))
    ax.set_yticks(range(len(cs))); ax.set_yticklabels(cs[::-1]); ax.set_ylim(-0.6, len(cs) - 0.1)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_xlabel("peak margin (dB): peak prominence − mean of shift null")
    ax.set_title("Peak margin in the five configurations", loc="left", fontsize=10, fontweight="bold")
    fig.text(0.012, 0.012, "Seeds 110–114. Circles: single seeds; diamond: median.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 0.82, 1))
    fig.savefig(os.path.join(OUT, "fig_five_configurations.png"), bbox_inches="tight", pad_inches=0.08); plt.close(fig)


if __name__ == "__main__":
    fig_knockout(); fig_jobb(); fig_table2()
    print("wrote figures to", OUT)
