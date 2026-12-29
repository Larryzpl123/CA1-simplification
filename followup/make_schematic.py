"""What the jitter null and the shift null each remove, measured on model output.
(a) within-cell and between-cell spike correlograms of the 320 pyramidal cells.
(b) population-rate power relative to the jitter-surrogate mean.
tau_GABA = 4 ms, intact and E->I removed; mean of seeds 400-404; 15 surrogates of each kind per seed.
Writes figures/fig_shift_null.png.
usage: python3 make_schematic.py [--cache file.npz]   (file is written if absent, reused if present)"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = sys.argv[sys.argv.index("--cache") + 1] if "--cache" in sys.argv else None
sys.argv = [sys.argv[0]]
sys.path.insert(0, HERE)
sys.path.insert(0, next(p for p in (os.path.join(HERE, "..", "v2"), os.path.join(HERE, "..", "github_upload", "v2"))
                        if os.path.isdir(p)))

TAU, SEEDS, N, BAND, NS, SMOOTH_HZ = 4, (400, 401, 402, 403, 404), 320, (20.0, 90.0), 15, 2.0
DRIVE = 6.0
LAG_MS, LAG_BIN = 100, 2           # correlogram range and bin, ms
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
C_OBS, C_JIT, C_SHIFT = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans", "savefig.dpi": 400})


def correlograms(t, ids, T):
    """Spike-pair rate at each lag divided by the rate expected without correlation:
    pairs from the same cell, and pairs from different cells."""
    nb = int(round(T * 1000)); L = 2 * nb
    x = np.zeros((N, nb)); np.add.at(x, (ids, np.minimum((t * 1000).astype(int), nb - 1)), 1)
    auto = np.fft.irfft((np.abs(np.fft.rfft(x, L, axis=1)) ** 2).sum(0), L)
    pop = np.fft.irfft(np.abs(np.fft.rfft(x.sum(0), L)) ** 2, L)
    n = x.sum(1); lag = np.arange(1, LAG_MS + 1); taper = nb - lag
    e_same = (n ** 2).sum() / nb ** 2 * taper
    e_diff = (n.sum() ** 2 - (n ** 2).sum()) / nb ** 2 * taper
    b = lambda y, e: y[lag].reshape(-1, LAG_BIN).sum(1) / e.reshape(-1, LAG_BIN).sum(1)
    return b(auto, e_same), b(pop - auto, e_diff)


def simulate():
    import followup_runs as F
    import spectral_null as S
    out = {}
    for knock in ("none", "ei"):
        Po, Pj, Ps = [], [], []
        C = {k: [] for k in ("o", "j", "s")}
        for sd in SEEDS:
            F.install_knockout(knock)
            try:
                r, (t, ids), _ = F._run_ids(320, 80, **F._pr3_kw(TAU, sd))
            finally:
                F.install_knockout("none")
            T = float(r["T"]); rng = np.random.default_rng(sd)
            sp = lambda tt: S.psd(S.pop_rate(tt, N, T), 1 / S.DT_S)
            tj = [S.jitter_surrogate(t, BAND, T, rng) for _ in range(NS)]
            ts = [np.mod(t + rng.uniform(0, T, N)[ids], T) for _ in range(NS)]
            f, P = sp(t); Po.append(P)
            Pj.append(np.mean([sp(q)[1] for q in tj], axis=0))
            Ps.append(np.mean([sp(q)[1] for q in ts], axis=0))
            C["o"].append(correlograms(t, ids, T))
            C["j"].append(np.mean([correlograms(q, ids, T) for q in tj], axis=0))
            C["s"].append(np.mean([correlograms(q, ids, T) for q in ts], axis=0))
        out[knock + "_Po"], out[knock + "_Pj"], out[knock + "_Ps"] = map(np.array, (Po, Pj, Ps))
        for k in C:
            out[knock + "_C" + k] = np.array(C[k])          # seed x (same, different) x lag
        out["f"] = f
    return out


def smooth(f, P):
    """Mean power in a sliding SMOOTH_HZ window, skipping bins within 4 bins of a drive harmonic."""
    df = f[1] - f[0]
    ok = np.abs(f - DRIVE * np.round(f / DRIVE)) > 4 * df
    n = int(SMOOTH_HZ / df); ker = np.ones(n) / n
    return np.convolve(np.where(ok, P, 0), ker, "same") / np.maximum(np.convolve(ok.astype(float), ker, "same"), 1e-9)


def load():
    if CACHE and os.path.exists(CACHE):
        return np.load(CACHE)
    d = simulate()
    if CACHE:
        np.savez_compressed(CACHE, **d)
    return d


def main():
    d = load()
    fig = plt.figure(figsize=(7.2, 7.4))
    L, R = 0.13, 0.985
    KN = (("none", "Intact network"), ("ei", "E\u2192I removed"))
    lag = np.arange(LAG_BIN / 2, LAG_MS, LAG_BIN) + 0.5
    ga = fig.add_gridspec(2, 2, wspace=0.10, hspace=0.16, left=L, right=R, top=0.955, bottom=0.505)
    for ri, name in enumerate(("same cell", "different cells")):
        axs = [fig.add_subplot(ga[ri, ci]) for ci in range(2)]
        for ax, (knock, title) in zip(axs, KN):
            y = {k: d[knock + "_C" + k][:, ri].mean(0) for k in "ojs"}
            ax.axhline(1, color=GRID, lw=0.8, zorder=0)
            ax.plot(lag, y["o"], color=C_OBS, lw=2.6)
            ax.plot(lag, y["s"], color=C_SHIFT, lw=1.3)
            ax.plot(lag, y["j"], color=C_JIT, lw=1.6, ls="--")
            ax.set_xlim(0, LAG_MS)
            print(title, name, {k: np.round(v[[0, 2, 5, 8, 12, 17, 25]], 3).tolist() for k, v in y.items()})
            if ri == 0:
                ax.set_title(title, loc="left", fontsize=8, color=INK2); ax.set_xticklabels([])
            else:
                ax.set_xlabel("lag between spikes (ms)")
        lo = min(a.get_ylim()[0] for a in axs); hi = max(a.get_ylim()[1] for a in axs)
        for a in axs:
            a.set_ylim(0 if ri == 0 else lo, hi)
            if ri == 1:
                a.set_yticks([0.95, 1.00, 1.05])
        axs[1].tick_params(labelleft=False)
        axs[0].set_ylabel(f"spike pairs, {name}\n(1 = no correlation)")
        axs[0].yaxis.set_label_coords(-0.165, 0.5)
    fig.text(0.012, 0.99, "a", fontsize=10, fontweight="bold", va="top")

    gb = fig.add_gridspec(1, 2, wspace=0.10, left=L, right=R, top=0.385, bottom=0.115)
    f = d["f"]; m = (f >= BAND[0]) & (f <= BAND[1])
    for ci, (knock, title) in enumerate((("none", "Intact network"), ("ei", "E\u2192I removed"))):
        ax = fig.add_subplot(gb[0, ci])
        o, j, s = (smooth(f, d[knock + k].mean(0)) for k in ("_Po", "_Pj", "_Ps"))
        yo, ys = 10 * np.log10(o / j)[m], 10 * np.log10(s / j)[m]
        ax.axhline(0, color=C_JIT, lw=1.6, ls="--")
        ax.plot(f[m], ys, color=C_SHIFT, lw=1.4)
        ax.plot(f[m], yo, color=C_OBS, lw=1.6)
        ax.set_xlim(*BAND); ax.set_ylim(-5.5, 7); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=8, color=INK2)
        ax.set_xlabel("frequency (Hz)")
        if ci == 0:
            ax.set_ylabel("power relative to\njitter-surrogate mean (dB)")
            ax.yaxis.set_label_coords(-0.165, 0.5)
        else:
            ax.set_yticklabels([])
        print(title, "| obs/jit and shift/jit (dB) at 22, 30, 40, 55, 70 Hz:",
              [(round(float(yo[np.argmin(abs(f[m] - q))]), 2), round(float(ys[np.argmin(abs(f[m] - q))]), 2))
               for q in (22, 30, 40, 55, 70)])
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=c, lw=1.6, ls=ls) for c, ls in ((C_OBS, "-"), (C_SHIFT, "-"), (C_JIT, "--"))],
               ["simulated spikes", "shift surrogates", "jitter surrogates"],
               frameon=False, fontsize=8, loc="lower center", ncols=3, bbox_to_anchor=(0.557, 0.005))
    fig.text(0.012, 0.42, "b", fontsize=10, fontweight="bold", va="top")
    out = os.path.join(HERE, "figures"); os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "fig_shift_null.png")); plt.close(fig)
    print("wrote", os.path.join(out, "fig_shift_null.png"))


if __name__ == "__main__":
    main()
