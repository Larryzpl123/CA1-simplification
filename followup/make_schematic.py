"""What the jitter null and the shift null each remove.
Top row: an illustration with made-up spike trains (not model output).
Bottom row: model output, tau_GABA = 4 ms, seeds 400-404, intact and E->I removed.
Writes figures/fig_shift_null.png.
usage: python3 make_schematic.py [--cache file.npz]   (cache = spectra saved by an earlier call)"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = sys.argv[sys.argv.index("--cache") + 1] if "--cache" in sys.argv else None
sys.argv = [sys.argv[0]]
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "github_upload", "v2"))

TAU, SEEDS, N, BAND, NS, SMOOTH_HZ = 4, (400, 401, 402, 403, 404), 320, (20.0, 90.0), 15, 2.0
DRIVE = 6.0
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
C_OBS, C_JIT, C_SHIFT = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans", "savefig.dpi": 220})


def simulate():
    import followup_runs as F
    import spectral_null as S
    out = {}
    for knock in ("none", "ei"):
        Po, Pj, Ps = [], [], []
        for sd in SEEDS:
            F.install_knockout(knock)
            try:
                r, (t, ids), _ = F._run_ids(320, 80, **F._pr3_kw(TAU, sd))
            finally:
                F.install_knockout("none")
            T = float(r["T"]); rng = np.random.default_rng(sd)
            sp = lambda tt: S.psd(S.pop_rate(tt, N, T), 1 / S.DT_S)
            f, P = sp(t); Po.append(P)
            Pj.append(np.mean([sp(S.jitter_surrogate(t, BAND, T, rng))[1] for _ in range(NS)], axis=0))
            Ps.append(np.mean([sp(np.mod(t + rng.uniform(0, T, N)[ids], T))[1] for _ in range(NS)], axis=0))
        out[knock + "_Po"], out[knock + "_Pj"], out[knock + "_Ps"] = map(np.array, (Po, Pj, Ps))
        out["f"] = f
    return out


def smooth(f, P):
    """Mean power in a sliding SMOOTH_HZ window, skipping bins within 4 bins of a drive harmonic."""
    df = f[1] - f[0]
    ok = np.abs(f - DRIVE * np.round(f / DRIVE)) > 4 * df
    n = int(SMOOTH_HZ / df); ker = np.ones(n) / n
    return np.convolve(np.where(ok, P, 0), ker, "same") / np.maximum(np.convolve(ok.astype(float), ker, "same"), 1e-9)


def toy(rng):
    """8 made-up cells firing every 25 ms, aligned across cells."""
    per, win, n = 25.0, 250.0, 8
    base = [np.arange(5, win, per) + rng.normal(0, 1.2, int(win // per)) for _ in range(n)]
    jit = [np.clip(b + rng.uniform(-25, 25, len(b)), 0, win) for b in base]
    shift = [np.mod(b + rng.uniform(0, win), win) for b in base]
    return win, (base, jit, shift)


def main():
    d = np.load(CACHE) if CACHE else simulate()
    fig = plt.figure(figsize=(10.5, 7.4))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 0.42], hspace=0.12, wspace=0.9,
                          left=0.08, right=0.985, top=0.865, bottom=0.575)
    gb = fig.add_gridspec(1, 6, wspace=0.9, left=0.08, right=0.985, top=0.415, bottom=0.07)
    win, sets = toy(np.random.default_rng(3))
    heads = (("Original", "each cell regular,\ncells aligned", C_OBS),
             ("Jitter surrogate", "every spike moved on its own (±25 ms):\nregularity and alignment both removed", C_JIT),
             ("Shift surrogate", "each cell's whole train slid by one offset:\nregularity kept, alignment removed", C_SHIFT))
    for ci, (trains, (h, sub, col)) in enumerate(zip(sets, heads)):
        ax = fig.add_subplot(gs[0, 2 * ci:2 * ci + 2])
        for k, tr in enumerate(trains):
            ax.plot(tr, np.full(len(tr), k), ls="", marker="|", ms=11, mew=1.6, color=col)
        ax.set_xlim(0, win); ax.set_ylim(-0.7, len(trains) - 0.3)
        ax.set_yticks([]); ax.set_xticks([]); ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
        ax.set_title(h, loc="left", fontsize=10, fontweight="bold", pad=30)
        ax.text(0, 1.04, sub, transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")
        if ci == 0:
            ax.set_ylabel("8 cells")
        ax2 = fig.add_subplot(gs[1, 2 * ci:2 * ci + 2])
        cnt, edges = np.histogram(np.concatenate(trains), bins=np.arange(0, win + 1, 5))
        ax2.bar(edges[:-1], cnt, width=4.2, align="edge", color=col)
        ax2.set_xlim(0, win); ax2.set_ylim(0, 8.5); ax2.set_yticks([0, 8]); ax2.set_xlabel("time (ms)")
        if ci == 0:
            ax2.set_ylabel("spikes\nper 5 ms")
    fig.text(0.08, 0.99, "Illustration with made-up spike trains (not model output)", fontsize=9, color=INK2, va="top")

    f = d["f"]; m = (f >= BAND[0]) & (f <= BAND[1])
    for ci, (knock, title) in enumerate((("none", "Intact network"), ("ei", "E→I removed"))):
        ax = fig.add_subplot(gb[0, 3 * ci:3 * ci + 3])
        o, j, s = (smooth(f, d[knock + k].mean(0)) for k in ("_Po", "_Pj", "_Ps"))
        yo, ys = 10 * np.log10(o / j)[m], 10 * np.log10(s / j)[m]
        ax.axhline(0, color=C_JIT, lw=2)
        ax.plot(f[m], ys, color=C_SHIFT, lw=2)
        ax.plot(f[m], yo, color=C_OBS, lw=2)
        ax.set_xlim(*BAND); ax.set_ylim(-5.5, 7); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        ax.set_xlabel("frequency (Hz)")
        if ci == 0:
            ax.set_ylabel("population-rate power relative to\njitter-surrogate mean (dB)")
            from matplotlib.lines import Line2D
            ax.legend([Line2D([], [], color=c, lw=2) for c in (C_OBS, C_SHIFT, C_JIT)],
                      ["simulated spikes", "shift-surrogate mean", "jitter-surrogate mean (0 dB)"],
                      frameon=False, fontsize=8, loc="lower right")
        print(title, "| obs/jit and shift/jit (dB) at 22, 30, 40, 55, 70 Hz:",
              [(round(float(yo[np.argmin(abs(f[m] - q))]), 2), round(float(ys[np.argmin(abs(f[m] - q))]), 2))
               for q in (22, 30, 40, 55, 70)])
    fig.text(0.08, 0.485, f"Model output: tau_GABA = {TAU} ms, mean of seeds {SEEDS[0]}–{SEEDS[-1]}, {NS} surrogates per seed, "
             f"{SMOOTH_HZ:g} Hz smoothing, drive harmonics removed", fontsize=9, color=INK2, va="top")
    out = os.path.join(HERE, "figures"); os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "fig_shift_null.png")); plt.close(fig)
    print("wrote", os.path.join(out, "fig_shift_null.png"))


if __name__ == "__main__":
    main()
