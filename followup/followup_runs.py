#!/usr/bin/env python3
"""
followup_runs.py -- the December 2026 follow-up runs for Version 6 of the paper.
Peilin Larry Zhong

This file does NOT edit the archived v4.0 code. It imports ca1_v2.py and
spectral_null.py from ../v2/ unchanged and refuses to run if their
hashes differ from the archived fingerprints, so every number it prints is
produced by the same model and statistic as the published log.

Jobs:

  ping    tau_GABA sweep on the 320+80 network, seeds 200-204, N_surr 1000,
          as in ping_scaling_test.py, with an optional pathway knockout and an
          optional second analysis band computed from the SAME simulations.
          Saves every per-seed number to ping_<knockout>.json.
          --knockout none   the paired intact reference. Per-seed values will NOT
                            equal the archived log (see "deterministic object
                            names" below); the environment check is running the
                            archived ping_scaling_test.py itself, unchanged
          --knockout ii     I->I weight set to 0          (review item C1)
          --knockout ei     E->I weight set to 0          (always run, prereg B)
          --band LO HI      extra band; the prereg uses 20 90 (C10/C14)

  analyze applies the frozen rules (PREREG_knockout_C9_2026-12-11.md, C-G) to
          ping_none.json and whichever of ping_ii.json / ping_ei.json exist.

  table2  the five Table 2 conditions: every seed's gamma p, the median, a
          Stouffer p per condition (after clipping) and Holm across the five
          conditions (pre-registration F)                          (C9/C12)
          (a new noise realization of Table 2, for the same reason)

  c2      descriptive check of review item C2, no pre-registration needed: for the
          intact 320+80 network (archived config, 30-80 Hz, seeds 200-204), is
          the notched peak a bump of its own in the UN-notched spectrum, or the
          shoulder of the nearest 6 Hz comb tooth? Prints, per seed, the notched
          peak, its distance from the tooth in bins (notch half-width = 4 bins),
          P(peak)/P(tooth), P(peak) against the median of the tooth-free bins
          within +/-3 Hz, and whether the peak is a local maximum of the
          un-notched PSD. Saves c2_tau<T>.png next to this file.
          The 'arch' column is the archived realization, shown for reference
          only; it is not expected to match.

WHY THE KNOCKOUT ZEROES A WEIGHT INSTEAD OF PASSING p_ii = 0
  build_and_run(p_ii=0) does not work: S_ii.connect(p=0) creates zero synapses
  and build_and_run raises "I->I has ZERO synapses (v1 failure)". Zeroing the
  weight keeps every connectivity draw identical to the archived run, so the
  knockout is a paired comparison on the same networks.

THE RULES
  Every decision rule (clip, Stouffer, Holm, the paired-margin test, the two
  regressions, the 2x2 attribution) comes from the frozen pre-registration
  PREREG_knockout_C9_2026-12-11.md. The ping jobs only produce data; analyze
  is the only place the rules are applied.

Run from this folder. The order is in the README at the top of the repository;
the pre-registrations fix it.
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = next((p for p in (os.path.normpath(os.path.join(HERE, "..", *d, "v2")) for d in ((), ("github_upload",)))
           if os.path.isdir(p)), os.path.normpath(os.path.join(HERE, "..", "v2")))
sys.path.insert(0, V2)

# archived fingerprints (run_all.sh WANT[], log header)
ARCHIVED = {"spectral_null.py": "5a50478f81c8", "ca1_v2.py": "817b29fbb9b6"}


def hash_gate():
    bad = []
    for fn, want in ARCHIVED.items():
        p = os.path.join(V2, fn)
        got = (hashlib.sha256(open(p, "rb").read()).hexdigest()[:12]
               if os.path.exists(p) else "MISSING")
        print(f"  {fn:<18} {got}  {'OK' if got == want else 'MISMATCH, expected ' + want}")
        if got != want:
            bad.append(fn)
    if bad:
        raise SystemExit("ABORTING: imported files are not the archived v4.0 code.")


hash_gate()

# brian2 2.10.1 does `import distutils`, which Python 3.12+ no longer ships.
# setuptools provides it through a .pth hook; when that hook is not processed
# (seen on Larry's Mac, 2026-12-11), importing setuptools installs the same shim.
# This only affects brian2's compiler check, not any number.
try:
    import distutils  # noqa: F401
except ModuleNotFoundError:
    import setuptools  # noqa: F401
    import distutils  # noqa: F401
    print("  distutils: provided via `import setuptools` (.pth hook not active)")

import ca1_v2 as V                                        # noqa: E402
from brian2 import ms                                     # noqa: E402

# ---- deterministic object names (found 2026-12-11) ---------------------------
# Brian2 names objects neurongroup, neurongroup_1, ... and reuses a name only
# after the old object is garbage-collected. Within a time step it runs objects
# sorted by name, so the order in which the E and I state updaters draw their
# membrane noise depends on which names were free, i.e. on how many earlier
# networks the cyclic garbage collector had already freed. The same seed can
# therefore give a different noise realization depending on what ran before it
# in the same process (verified: seed 202 at tau = 24 gives 31.0 Hz after
# [200] and 34.9 Hz after [200, 201]). Connectivity is not affected (it is drawn
# in creation order at connect time). Collecting garbage before every network
# makes the names, and so the result, a function of the seed alone.
import gc                                                 # noqa: E402
_ORIG_BUILD = V.build_and_run


def _build_and_run_deterministic(*a, **k):
    gc.collect()
    return _ORIG_BUILD(*a, **k)


V.build_and_run = _build_and_run_deterministic
from spectral_null import test_rhythm, print_version_banner  # noqa: E402

# ---- identical to ping_scaling_test.py ---------------------------------------
TAU_GRID = [2, 3, 4, 6, 8, 12, 16, 24]   # ms
PING_SEEDS = [200, 201, 202, 203, 204]
PING_NSURR = 1000
ARCHIVE_BAND = (30.0, 80.0)
DRIVE_HZ = 6.0

# ---- knockout: zero one pathway's weight, keep its synapses ------------------
_ORIG_SCALED = V.scaled_weights
_INDEX = {"ee": 0, "ei": 1, "ie": 2, "ii": 3}


def install_knockout(path):
    if path == "none":
        V.scaled_weights = _ORIG_SCALED
        return

    def knocked(*a, **k):
        w = list(_ORIG_SCALED(*a, **k))
        w[_INDEX[path]] = 0.0 * w[_INDEX[path]]          # keeps the unit
        return tuple(w)
    V.scaled_weights = knocked


def regress(tau, f_med):
    T = 1000.0 / np.asarray(f_med, float)
    return stats.linregress(np.asarray(tau, float), T)


def band_key(b):
    return f"{b[0]:g}-{b[1]:g}"


def job_ping(args):
    """Run one condition and SAVE every per-seed number to ping_<knockout>.json.
    No statistics beyond a quick look; the frozen rules live in job_analyze."""
    bands = [ARCHIVE_BAND]
    if args.band:
        bands.append((float(args.band[0]), float(args.band[1])))
    install_knockout(args.knockout)
    print_version_banner({
        "job": "ping (320+80, normalize=True)",
        "knockout": args.knockout,
        "bands": ", ".join(f"{band_key(b)} Hz" for b in bands),
        "tau_GABA sweep": f"{TAU_GRID} ms",
        "seeds": PING_SEEDS,
        "N_surr": PING_NSURR,
    })
    print()
    out = {"knockout": args.knockout, "n_surr": PING_NSURR, "seeds": PING_SEEDS,
           "tau": TAU_GRID, "bands": [band_key(b) for b in bands], "runs": []}
    for tg in TAU_GRID:
        for sd in PING_SEEDS:
            rec = {"tau": tg, "seed": sd}
            try:
                r = V.build_and_run(320, 80, int_model="lif", tau_gaba=tg * ms,
                                    p_ie=V.P_IE_BASE, seed_val=sd, normalize=True)
            except AssertionError as e:
                # a knocked-out network can fall silent: that is a result
                rec["silent"] = str(e)
                out["runs"].append(rec)
                print(f"  tau={tg:>2}ms seed={sd}: SILENT ({e})", flush=True)
                continue
            rec["rate_e"] = float(r["rate_e"]); rec["rate_i"] = float(r["rate_i"])
            for b in bands:
                g = test_rhythm(r["spikes_e"], r["n_exc"], r["T"], band=b,
                                n_surr=PING_NSURR, method="jitter", seed=sd,
                                drive_hz=DRIVE_HZ)
                rec[band_key(b)] = {k: g[k] for k in
                                    ("p", "obs_db", "null_mean", "fpk",
                                     "is_rhythm", "band_edge")}
            out["runs"].append(rec)
            print(f"  tau={tg:>2}ms seed={sd} rate_E={rec['rate_e']:5.1f} "
                  f"rate_I={rec['rate_i']:5.1f} | " +
                  " | ".join(f"[{band_key(b)}] p={rec[band_key(b)]['p']:.3f} "
                             f"pk={rec[band_key(b)]['fpk']:.1f}" for b in bands),
                  flush=True)
    path = os.path.join(HERE, f"ping_{args.knockout}.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\nwrote {path}")
    print("Statistics: run `followup_runs.py analyze` once ping_none.json and the")
    print("knockout file(s) exist.")


# ---- frozen rules: PREREG_knockout_C9_2026-12-11.md --------------------------
ALPHA = 0.05
PRIMARY_BAND = "20-90"


def clip_p(p, n_surr):
    return min(float(p), n_surr / (n_surr + 1.0))              # C.1


def stouffer(ps):
    return float(stats.combine_pvalues(ps, method="stouffer").pvalue)  # C.2


def holm(pvals):                                               # C.3
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def presence(data, band):
    """C: Stouffer over seeds (silent seed counts as p = clip(1)), Holm over tau."""
    n = data["n_surr"]
    taus = data["tau"]
    p_tau = []
    for tg in taus:
        ps = []
        for r in (x for x in data["runs"] if x["tau"] == tg):
            ps.append(clip_p(r[band]["p"] if band in r else 1.0, n))
        p_tau.append(stouffer(ps))
    adj = holm(p_tau)
    return {tg: (p_tau[i], adj[i], adj[i] < ALPHA) for i, tg in enumerate(taus)}


def margins(data, band, tg):
    """seed -> obs_db - null_mean, silent seeds omitted."""
    return {r["seed"]: r[band]["obs_db"] - r[band]["null_mean"]
            for r in data["runs"] if r["tau"] == tg and band in r}


def slope_test(data, band, rhythm_only):
    """E: period vs tau. Primary = every non-silent seed; secondary = is_rhythm only."""
    taus, fmed = [], []
    for tg in data["tau"]:
        fs = [r[band]["fpk"] for r in data["runs"] if r["tau"] == tg and band in r
              and (r[band]["is_rhythm"] or not rhythm_only)]
        if fs:
            taus.append(tg); fmed.append(float(np.median(fs)))
    if len(taus) < 3:
        return None
    reg = regress(taus, fmed)
    return reg, len(taus)


def edge_report(data, band):
    """G: per tau, how many non-silent seeds have their peak on a band edge."""
    rep = {}
    for tg in data["tau"]:
        recs = [r for r in data["runs"] if r["tau"] == tg and band in r]
        rep[tg] = (sum(r[band]["band_edge"] for r in recs), len(recs))
    return rep


def job_analyze(args):
    band = PRIMARY_BAND
    files = {k: os.path.join(HERE, f"ping_{k}.json") for k in ("none", "ii", "ei")}
    data = {k: json.load(open(p)) for k, p in files.items() if os.path.exists(p)}
    if "none" not in data:
        raise SystemExit("ping_none.json missing: the intact reference is required.")
    for k, d in data.items():
        if band not in d["bands"]:
            raise SystemExit(f"ping_{k}.json has no {band} Hz band (rerun with --band 20 90).")

    print(f"Frozen rules: PREREG_knockout_C9_2026-12-11.md   band = {band} Hz   alpha = {ALPHA}")
    print()
    pres = {k: presence(d, band) for k, d in data.items()}
    for k in data:
        print(f"[{k}] presence per tau (Stouffer over seeds, Holm over {len(data[k]['tau'])} tau)")
        edges = edge_report(data[k], band)
        for tg, (p, a, ok) in pres[k].items():
            n_sil = sum(1 for r in data[k]["runs"] if r["tau"] == tg and "silent" in r)
            e, n = edges[tg]
            flag = "  <- >half on band edge (G)" if n and e > n / 2 else ""
            print(f"  tau={tg:>2}  p_stouffer={p:.2e}  p_holm={a:.2e}  "
                  f"present={str(ok):<5}  silent={n_sil}  edge={e}/{n}{flag}")
        for name, ronly in (("primary (all seeds)", False), ("secondary (is_rhythm only)", True)):
            st = slope_test(data[k], band, ronly)
            if st is None:
                print(f"  slope {name}: fewer than 3 tau, no regression")
            else:
                reg, n = st
                acc = reg.slope > 0 and reg.pvalue < ALPHA
                print(f"  slope {name}: {reg.slope:+.3f} +/- {reg.stderr:.3f}  "
                      f"R^2={reg.rvalue**2:.3f}  p={reg.pvalue:.5f}  n={n}  "
                      f"accepted={acc}")
        print()

    R = [tg for tg, (_, _, ok) in pres["none"].items() if ok]
    print(f"R (tau where intact is present) = {R}")
    if len(R) < 3:
        print("|R| < 3: intact itself is not stable in this band. Stop (D).")
        return

    verdict = {}
    for k in ("ii", "ei"):
        if k not in data:
            continue
        print(f"\n[{k}] paired comparison against intact on R (D)")
        cls = []
        for tg in R:
            mi = margins(data["none"], band, tg)
            mk = margins(data[k], band, tg)
            common = sorted(set(mi) & set(mk))
            present = pres[k][tg][2]
            med_int = float(np.median(list(mi.values())))
            if common:
                drop = float(np.median([mi[s] - mk[s] for s in common]))
                big = drop >= 0.5 * med_int
            else:
                drop, big = float("nan"), True      # every knockout seed silent
            c = ("weakened" if big else "survives") if present else \
                ("gone" if big else "inconclusive")
            cls.append(c)
            print(f"  tau={tg:>2}  present={str(present):<5}  median intact margin={med_int:5.2f} dB  "
                  f"median paired drop={drop:5.2f} dB  paired seeds={len(common)}  -> {c}")
        half = len(R) / 2
        if cls.count("gone") > half:
            v = "gone"
        elif cls.count("survives") > half:
            v = "survives"
        else:
            v = "inconclusive"
        verdict[k] = v
        print(f"  sweep verdict ({k}): {v}   counts: " +
              ", ".join(f"{c}={cls.count(c)}" for c in ("survives", "weakened", "gone", "inconclusive")))

    if "ii" in verdict and "ei" in verdict:
        table = {("survives", "gone"): "PING",
                 ("gone", "survives"): "ING",
                 ("survives", "survives"): "both pathways suffice (redundant); "
                                           "no 'generator is the E-I-E loop'",
                 ("gone", "gone"): "both pathways necessary (mixed / interacting)"}
        key = (verdict["ii"], verdict["ei"])
        print(f"\nAttribution (E, 2x2): ii={key[0]}, ei={key[1]} -> "
              f"{table.get(key, 'no attribution (an inconclusive/weakened cell)')}")
    print("\nInterpretation of each single knockout follows the table in E; slopes for a")
    print("'gone' condition are printed but not interpreted.")


def job_table2(args):
    seeds = args.seeds
    print_version_banner({
        "job": "table2 per-seed gamma p (frozen rules F)",
        "seeds": seeds,
        "N_surr": V.N_SURR,
        "combine": "stouffer (after clip to N/(N+1))",
        "correct": "holm over the 5 conditions",
    })
    print()
    names, meds, combined = [], [], []
    for name, ne, ni, im, pie, nrm in V.CONDITIONS:
        gp = []
        for s in seeds:
            r = V.build_and_run(ne, ni, int_model=im, p_ie=pie, seed_val=s,
                                normalize=nrm)
            g, _ = V.rhythm_pvals(r, seed=s)
            gp.append(g["p"])
        c = stouffer([clip_p(p, V.N_SURR) for p in gp])
        names.append(name); meds.append(float(np.median(gp))); combined.append(c)
        print(f"  {name:<32} per-seed p {[round(x, 4) for x in gp]} "
              f"| median {np.median(gp):.3f} | stouffer {c:.2e}", flush=True)
    adj = holm(combined)
    print()
    print(f"  {'condition':<32}{'median':>8}{'stouffer':>12}{'holm':>12}{'sig':>6}")
    for n_, m_, c_, a_ in zip(names, meds, combined, adj):
        print(f"  {n_:<32}{m_:>8.3f}{c_:>12.2e}{a_:>12.2e}{str(a_ < ALPHA):>6}")
    print(f"\n  significant conditions: {int(np.sum(adj < ALPHA))} of {len(names)}")
    print()
    print("Archived medians (another noise realization, for reference only):")
    print(".011, .073, .133, .103, .001 (log lines 454-458).")
    print("This job re-reports the null-alone p; Table 2's verdict column also uses")
    print("the screens (is_rhythm), which this job does not change.")



# archived per-seed notched peaks, Scaled 4x, seeds 200-204 in order
# (larry_v4_20260717_163239.log, Scaled 4x table)
ARCHIVED_PEAKS = {
    2: [53.3, 63.6, 61.8, 54.7, 78.5], 3: [47.2, 61.2, 55.2, 49.8, 60.8],
    4: [55.9, 55.2, 62.0, 45.3, 45.2], 6: [44.1, 36.7, 41.5, 54.9, 46.9],
    8: [39.9, 40.5, 40.4, 40.5, 38.6], 12: [38.0, 35.0, 30.6, 36.9, 33.3],
    16: [30.8, 35.0, 33.1, 32.8, 31.6], 24: [30.8, 30.5, 31.0, 32.6, 33.6],
}


def job_c2(args):
    import spectral_null as S
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    install_knockout("none")
    print_version_banner({
        "job": "c2 (un-notched spectrum vs comb tooth, intact 320+80)",
        "band": f"{ARCHIVE_BAND[0]:g}-{ARCHIVE_BAND[1]:g} Hz (archived)",
        "tau_GABA": f"{args.tau} ms",
        "seeds": PING_SEEDS,
    })
    print()
    fs = 1.0 / S.DT_S
    notch_bins = 4.0
    for tg in args.tau:
        fig, axes = plt.subplots(len(PING_SEEDS), 1, figsize=(8, 2.0 * len(PING_SEEDS)),
                                 squeeze=False)
        axes = axes[:, 0]
        print(f"tau_GABA = {tg} ms")
        print(f"  {'seed':>5}{'peak':>7}{'arch':>7}{'tooth':>7}{'d(bins)':>9}"
              f"{'Ppk/Ptooth dB':>15}{'Ppk/local dB':>14}{'local max':>11}")
        for ax, sd, k_ in zip(axes, PING_SEEDS, range(len(PING_SEEDS))):
            r = V.build_and_run(320, 80, int_model="lif", tau_gaba=tg * ms,
                                p_ie=V.P_IE_BASE, seed_val=sd, normalize=True)
            rate = S.pop_rate(r["spikes_e"], r["n_exc"], r["T"])
            f, P = S.psd(rate, fs)
            df = f[1] - f[0]
            _, fpk, _ = S.prominence_notched(f, P, ARCHIVE_BAND, DRIVE_HZ, notch_bins)
            tooth = round(fpk / DRIVE_HZ) * DRIVE_HZ
            j = int(np.argmin(np.abs(f - fpk)))
            jt = int(np.argmin(np.abs(f - tooth)))
            d_bins = (fpk - tooth) / df
            ratio = 10 * np.log10(P[j] / P[jt])
            local_max = bool(P[j] > P[j - 1] and P[j] > P[j + 1])
            # local background: bins within +/-3 Hz of the peak that are outside
            # every notch and not within 1 bin of the peak itself
            near = np.abs(f - fpk) <= 3.0
            free = np.ones_like(f, dtype=bool)
            for kk in range(1, int(S.FIT_HI / DRIVE_HZ) + 2):
                free &= np.abs(f - kk * DRIVE_HZ) > notch_bins * df
            sel = near & free & (np.abs(f - fpk) > 1.5 * df)
            local_db = 10 * np.log10(P[j] / np.median(P[sel]))
            arch = ARCHIVED_PEAKS.get(tg, [None] * 5)[k_]
            print(f"  {sd:>5}{fpk:>7.1f}{(arch if arch else float('nan')):>7.1f}"
                  f"{tooth:>7.0f}{d_bins:>+9.1f}{ratio:>15.1f}"
                  f"{local_db:>14.1f}{str(local_max):>11}", flush=True)

            lo, hi = fpk - 6.0, fpk + 6.0
            m = (f >= lo) & (f <= hi)
            ax.semilogy(f[m], P[m], lw=0.8, color="k")
            for kk in range(int(lo // DRIVE_HZ), int(hi // DRIVE_HZ) + 2):
                c = kk * DRIVE_HZ
                ax.axvspan(c - notch_bins * df, c + notch_bins * df,
                           color="0.85", lw=0)
            ax.axvline(fpk, color="C3", lw=0.8)
            ax.set_xlim(lo, hi)
            ax.set_ylabel(f"seed {sd}", fontsize=8)
        axes[-1].set_xlabel("frequency (Hz); grey = notched bins, red = notched peak")
        fig.suptitle(f"C2: un-notched PSD around the notched peak, tau_GABA = {tg} ms",
                     fontsize=9)
        fig.tight_layout()
        out = os.path.join(HERE, f"c2_tau{tg}.png")
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"  wrote {out}")
        print()
    print("Reference, measured leakage of a comb tooth (spectral_null.py, sigma = 3 ms")
    print("locking, worst case): +1 bin +25.6 dB, +2 bins +3.2 dB, +3 bins -0.9 dB.")
    print("So at d >= 4 bins the documented leakage is already below background.")
    print("Single PSD bins are noisy (about 3 Welch segments at 20 s); judge with the")
    print("figure and the Ppk/local column, not the local-max flag alone.")
    print("'arch' = archived per-seed peak, a different noise realization of the same")
    print("seed (object-name ordering); reference only, not expected to match.")


# ---- EXPLORATORY (2026-12-12, NOT pre-registered) ----------------------------
# Question raised by the knockout results: in each knockout the spectral peak sits
# near the firing rate of the faster population (ii: peak ~ rate_I, ei: peak ~
# rate_E). The power spectrum of a population rate is the sum of the single-cell
# spectra plus the cross-cell terms, so a population of regular but UNSYNCHRONISED
# cells also shows a peak at its firing rate, and the jitter null (which destroys
# each cell's own timing too) calls it significant. The circular-shift surrogate
# separates the two: every cell's spike train is rotated by its own random offset,
# which keeps each cell's ISI structure and destroys between-cell timing.
#   p_shift small  -> the peak needs between-cell synchrony (a network rhythm)
#   p_shift large  -> single-cell regularity is enough to produce the peak
# The theta drive is common input, so shifting also removes drive-locked
# synchrony; the comb is notched in both the observed and surrogate statistic.
_MON = []
_ORIG_SPIKEMON = V.SpikeMonitor


def _recording_spikemonitor(*a, **k):
    m = _ORIG_SPIKEMON(*a, **k)
    _MON.append(m)
    return m


def _run_with_ids(tg, sd):
    """build_and_run, plus per-neuron spike trains for E and I (transient cut)."""
    from brian2 import second
    V.SpikeMonitor = _recording_spikemonitor
    try:
        r = V.build_and_run(320, 80, int_model="lif", tau_gaba=tg * ms,
                            p_ie=V.P_IE_BASE, seed_val=sd, normalize=True)
        tr = float(V.TRANSIENT / second)
        out = []
        for m in _MON[-2:]:
            t = np.asarray(m.t / second); i = np.asarray(m.i)
            keep = t > tr
            out.append((t[keep] - tr, i[keep].copy()))
    finally:
        _MON.clear()                      # drop references before the next network
        V.SpikeMonitor = _ORIG_SPIKEMON
    return r, out[0], out[1]


def _shift_test(t, ids, n, T, band, n_surr, rng):
    import spectral_null as S
    fs = 1.0 / S.DT_S

    def stat(tt):
        f, P = S.psd(S.pop_rate(tt, n, T), fs)
        obs, fpk, _ = S.prominence_notched(f, P, band, DRIVE_HZ)
        return obs, fpk
    obs, fpk = stat(t)
    null = np.empty(n_surr)
    for k in range(n_surr):
        off = rng.uniform(0.0, T, size=n)
        null[k] = stat(np.mod(t + off[ids], T))[0]
    p = (1 + np.sum(null >= obs)) / (n_surr + 1)
    return float(obs), float(fpk), float(null.mean()), float(p)


def job_shift(args):
    band = (20.0, 90.0)
    install_knockout(args.knockout)
    print_version_banner({
        "job": "shift (EXPLORATORY, not pre-registered)",
        "knockout": args.knockout,
        "band": "20-90 Hz",
        "tau_GABA sweep": f"{TAU_GRID} ms",
        "seeds": PING_SEEDS,
        "N_shift": args.n,
    })
    print()
    print("  E = pyramidal population (the one every other job analyses), I = interneurons")
    out = {"knockout": args.knockout, "n_shift": args.n, "runs": []}
    for tg in TAU_GRID:
        for sd in PING_SEEDS:
            try:
                r, (te, ie), (ti, ii_) = _run_with_ids(tg, sd)
            except AssertionError as e:
                print(f"  tau={tg:>2}ms seed={sd}: SILENT ({e})", flush=True)
                continue
            rng = np.random.default_rng(10_000 * tg + sd)
            oe, fe, ne, pe = _shift_test(te, ie, 320, r["T"], band, args.n, rng)
            oi, fi, ni, pi = _shift_test(ti, ii_, 80, r["T"], band, args.n, rng)
            out["runs"].append(dict(tau=tg, seed=sd, rate_e=float(r["rate_e"]),
                                    rate_i=float(r["rate_i"]),
                                    E=dict(obs_db=oe, fpk=fe, shift_null=ne, p_shift=pe),
                                    I=dict(obs_db=oi, fpk=fi, shift_null=ni, p_shift=pi)))
            print(f"  tau={tg:>2}ms seed={sd} rate_E={r['rate_e']:5.1f} rate_I={r['rate_i']:5.1f} | "
                  f"E: pk={fe:5.1f} obs={oe:5.2f} shiftnull={ne:5.2f} p_shift={pe:.3f} | "
                  f"I: pk={fi:5.1f} obs={oi:5.2f} shiftnull={ni:5.2f} p_shift={pi:.3f}",
                  flush=True)
    path = os.path.join(HERE, f"shift_{args.knockout}.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\nwrote {path}")


# ==============================================================================
# SECOND PRE-REGISTRATION: PREREG2_shift_2026-12-12.md  (jobs run2 / analyze2)
# Two nulls per run on the pyramidal population, 20-90 Hz:
#   jitter null  (archived test_rhythm)  -> is there temporal structure here
#   shift null   (per-cell circular shift) -> does it need between-cell synchrony
# plus one screen per seed (band edge). k_drive is always None on the notched
# path and k_rate is not used (PREREG2, Tier 1). Fresh seeds only.
# ==============================================================================
PR2_BAND = (20.0, 90.0)
PR2_NSURR = 2000
PR2_SEEDS = [300, 301, 302, 303, 304]
PR2_T2_SEEDS = [110, 111, 112, 113, 114]


def _run_ids(ne, ni, **kw):
    """build_and_run with any arguments, plus per-neuron E and I spike trains."""
    from brian2 import second
    V.SpikeMonitor = _recording_spikemonitor
    try:
        r = V.build_and_run(ne, ni, **kw)
        tr = float(V.TRANSIENT / second)
        out = []
        for m in _MON[-2:]:
            t = np.asarray(m.t / second); i = np.asarray(m.i)
            keep = t > tr
            out.append((t[keep] - tr, i[keep].copy()))
    finally:
        _MON.clear()
        V.SpikeMonitor = _ORIG_SPIKEMON
    return r, out[0], out[1]


def _measure(ne, ni, sd, rng_key, **kw):
    rec = {"seed": sd}
    try:
        r, (te, ie), (ti, ii_) = _run_ids(ne, ni, seed_val=sd, **kw)
    except AssertionError as e:
        rec["silent"] = str(e)
        return rec
    g = test_rhythm(r["spikes_e"], r["n_exc"], r["T"], band=PR2_BAND,
                    n_surr=PR2_NSURR, method="jitter", seed=sd, drive_hz=DRIVE_HZ)
    rng = np.random.default_rng(rng_key)
    oe, fe, ne_, pe = _shift_test(te, ie, ne, r["T"], PR2_BAND, PR2_NSURR, rng)
    oi, fi, ni_, pi = _shift_test(ti, ii_, ni, r["T"], PR2_BAND, 200, rng)
    assert abs(oe - g["obs_db"]) < 1e-9, "shift and jitter tests disagree on obs_db"
    rec.update(rate_e=float(r["rate_e"]), rate_i=float(r["rate_i"]),
               p_jit=g["p"], obs_db=g["obs_db"], jit_null=g["null_mean"],
               fpk=g["fpk"], band_edge=g["band_edge"],
               k_drive=g["k_drive"], p_shift=pe, shift_null=ne_,
               I_fpk=fi, I_p_shift=pi)
    return rec


def _pr2_line(tag, rec):
    if "silent" in rec:
        print(f"  {tag} seed={rec['seed']}: SILENT", flush=True)
    else:
        print(f"  {tag} seed={rec['seed']} rate_E={rec['rate_e']:5.1f} rate_I={rec['rate_i']:5.1f} "
              f"pk={rec['fpk']:5.1f} obs={rec['obs_db']:5.2f} p_jit={rec['p_jit']:.3f} "
              f"p_shift={rec['p_shift']:.3f} edge={int(rec['band_edge'])} "
              f"kdrive={rec['k_drive']} | I: pk={rec['I_fpk']:5.1f} p_shift={rec['I_p_shift']:.3f}",
              flush=True)


def _jobb_probs():
    from math import sqrt
    base = dict(p_ee=V.P_EE_BASE, p_ei=V.P_EI_BASE, p_ie=V.P_IE_BASE, p_ii=V.P_II_BASE)
    pre_big = dict(p_ee=320, p_ei=320, p_ie=80, p_ii=80)
    pre_small = dict(p_ee=80, p_ei=80, p_ie=20, p_ii=20)
    out = {}
    for k in base:                         # Borgers 2017 Sec. 30.3, as in job_b
        cv2 = (1.0 - base[k]) / (base[k] * pre_big[k])
        out[k] = 1.0 / (1.0 + cv2 * pre_small[k])
    return base, out


def job_run2(args):
    name = args.cond
    print_version_banner({
        "job": f"run2 {name} (PREREG2)", "band": "20-90 Hz",
        "N_surr (jitter, shift)": PR2_NSURR,
    })
    print()
    out = {"cond": name, "n_surr": PR2_NSURR, "runs": []}
    if name in ("none", "ii", "ei", "small_base", "small_cv"):
        base, small = _jobb_probs()
        if name in ("none", "ii", "ei"):
            install_knockout(name); ne, ni, pk = 320, 80, base
        else:
            install_knockout("none"); ne, ni = 80, 20
            pk = base if name == "small_base" else small
            print("  probabilities:", {k: round(v, 4) for k, v in pk.items()})
        out["tau"] = TAU_GRID; out["seeds"] = PR2_SEEDS
        for tg in TAU_GRID:
            for sd in PR2_SEEDS:
                rec = _measure(ne, ni, sd, 10_000 * tg + sd, int_model="lif",
                               tau_gaba=tg * ms, p_ie=pk["p_ie"], p_ee=pk["p_ee"],
                               p_ei=pk["p_ei"], p_ii=pk["p_ii"], normalize=True)
                rec["tau"] = tg
                out["runs"].append(rec); _pr2_line(f"tau={tg:>2}ms", rec)
    elif name == "table2":
        install_knockout("none")
        out["conditions"] = [c[0] for c in V.CONDITIONS]; out["seeds"] = PR2_T2_SEEDS
        for ci, (cname, ne, ni, im, pie, nrm) in enumerate(V.CONDITIONS):
            for sd in PR2_T2_SEEDS:
                rec = _measure(ne, ni, sd, 1_000_000 * (ci + 1) + sd, int_model=im,
                               p_ie=pie, normalize=nrm)
                rec["condition"] = cname
                out["runs"].append(rec); _pr2_line(f"{cname[:28]:<28}", rec)
    path = os.path.join(HERE, f"pr2_{name}.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\nwrote {path}")


def _pr2_group(recs, n):
    """One (condition, tau) or one Table-2 condition: combined p for both nulls,
    and the screen count. Silent seeds count as p = 1 on both nulls."""
    pj = [clip_p(r.get("p_jit", 1.0), n) for r in recs]
    ps = [clip_p(r.get("p_shift", 1.0), n) for r in recs]
    live = [r for r in recs if "silent" not in r]
    flagged = sum(1 for r in live if r["band_edge"])
    return stouffer(pj), stouffer(ps), flagged, len(live), len(recs)


def _pr2_presence(data):
    n = data["n_surr"]
    g = [_pr2_group([r for r in data["runs"] if r["tau"] == t], n) for t in data["tau"]]
    hj, hs = holm([x[0] for x in g]), holm([x[1] for x in g])
    out = {}
    for i, t in enumerate(data["tau"]):
        screens_ok = not (g[i][3] and g[i][2] > g[i][3] / 2)
        out[t] = dict(pj=hj[i], ps=hs[i], flagged=g[i][2], live=g[i][3],
                      silent=g[i][4] - g[i][3], screens_ok=screens_ok,
                      net=bool(hj[i] < ALPHA and hs[i] < ALPHA and screens_ok and g[i][3] > 0))
    return out


def _pr2_slope(data, clean_only):
    taus, fmed = [], []
    for t in data["tau"]:
        fs = [r["fpk"] for r in data["runs"] if r["tau"] == t and "silent" not in r
              and (not clean_only or (r["p_jit"] <= ALPHA and r["p_shift"] <= ALPHA))]
        if fs:
            taus.append(t); fmed.append(float(np.median(fs)))
    if len(taus) < 3:
        return None
    return regress(taus, fmed), len(taus)


def _pr2_print_cond(k, d, pres):
    print(f"[{k}] per tau: Holm-corrected Stouffer p for each null, screens, verdict")
    for t, v in pres.items():
        print(f"  tau={t:>2}  p_jit={v['pj']:.2e}  p_shift={v['ps']:.2e}  "
              f"flagged={v['flagged']}/{v['live']}  silent={v['silent']}  "
              f"network_rhythm={v['net']}")
    acc = {}
    for nm, co in (("primary (all seeds)", False), ("secondary (seeds with both p <= .05)", True)):
        st = _pr2_slope(d, co)
        if st is None:
            print(f"  slope {nm}: fewer than 3 tau, no regression"); acc[co] = False
        else:
            reg, n = st
            acc[co] = bool(reg.slope > 0 and reg.pvalue < ALPHA)
            print(f"  slope {nm}: {reg.slope:+.3f} +/- {reg.stderr:.3f}  "
                  f"R^2={reg.rvalue**2:.3f}  p={reg.pvalue:.5f}  n={n}  accepted={acc[co]}")
    print()
    return acc[False]


def job_analyze2(args):
    def load(k):
        p = os.path.join(HERE, f"pr2_{k}.json")
        return json.load(open(p)) if os.path.exists(p) else None
    print(f"Frozen rules: PREREG2_shift_2026-12-12.md   band = 20-90 Hz   alpha = {ALPHA}\n")
    D = {k: load(k) for k in ("none", "ii", "ei", "small_base", "small_cv", "table2")}
    P, S = {}, {}
    for k in ("none", "ii", "ei", "small_base", "small_cv"):
        if D[k]:
            P[k] = _pr2_presence(D[k]); S[k] = _pr2_print_cond(k, D[k], P[k])

    # ---- A. knockouts ----
    if "none" in P:
        R = [t for t, v in P["none"].items() if v["net"]]
        print(f"A. KNOCKOUTS.  R (tau where intact is a network rhythm) = {R}")
        verdict = {}
        if len(R) < 3:
            print("   |R| < 3: stop, no knockout verdict.")
        else:
            def marg(d, t):
                return {r["seed"]: r["obs_db"] - r["shift_null"] for r in d["runs"]
                        if r["tau"] == t and "silent" not in r}
            for k in ("ii", "ei"):
                if k not in P:
                    continue
                cls = []
                for t in R:
                    mi, mk = marg(D["none"], t), marg(D[k], t)
                    common = sorted(set(mi) & set(mk))
                    med = float(np.median(list(mi.values())))
                    if common:
                        drop = float(np.median([mi[s_] - mk[s_] for s_ in common]))
                        big = drop >= 0.5 * med
                    else:
                        drop, big = float("nan"), True
                    pr = P[k][t]["net"]
                    c = ("weakened" if big else "survives") if pr else \
                        ("gone" if big else "inconclusive")
                    cls.append(c)
                    print(f"   {k} tau={t:>2}  network_rhythm={str(pr):<5}  intact margin={med:5.2f} dB  "
                          f"paired drop={drop:5.2f} dB  -> {c}")
                half = len(R) / 2
                verdict[k] = next((c for c in ("survives", "weakened", "gone", "inconclusive")
                                   if cls.count(c) > half), "mixed")
                print(f"   sweep verdict ({k}): {verdict[k]}   " +
                      ", ".join(f"{c}={cls.count(c)}" for c in
                                ("survives", "weakened", "gone", "inconclusive")))
            if len(verdict) == 2:
                table = {("survives", "gone"): "PING",
                         ("gone", "survives"): "ING",
                         ("survives", "survives"): "redundant pathways",
                         ("gone", "gone"): "both pathways are required",
                         ("survives", "weakened"): "E->I contributes but is not strictly necessary",
                         ("weakened", "survives"): "I->I contributes but is not strictly necessary"}
                key = (verdict["ii"], verdict["ei"])
                print(f"   ATTRIBUTION: ii={key[0]}, ei={key[1]} -> "
                      f"{table.get(key, 'no attribution')}")
                print(f"   intact primary slope accepted: {S['none']}")
        print()

    # ---- B. Job B ----
    if "small_base" in P or "small_cv" in P:
        print("B. JOB B (80+20).  passes = present at 6 or more of the 8 tau "
              "AND primary slope accepted")
        for k in ("small_base", "small_cv"):
            if k in P:
                n_net = sum(v["net"] for v in P[k].values())
                print(f"   {k}: network rhythm at {n_net}/8 tau, slope accepted={S[k]}  "
                      f"-> passes={bool(n_net >= 6 and S[k])}")
        print()

    # ---- C. Table 2 ----
    if D["table2"]:
        d = D["table2"]; n = d["n_surr"]
        g = [_pr2_group([r for r in d["runs"] if r["condition"] == c], n)
             for c in d["conditions"]]
        hj, hs = holm([x[0] for x in g]), holm([x[1] for x in g])
        print("C. TABLE 2 (seeds 110-114; Holm over the 5 conditions, each null separately)")
        k_ = 0
        for i, c in enumerate(d["conditions"]):
            ok = not (g[i][3] and g[i][2] > g[i][3] / 2)
            net = bool(hj[i] < ALPHA and hs[i] < ALPHA and ok)
            k_ += net
            print(f"   {c:<32} p_jit={hj[i]:.2e}  p_shift={hs[i]:.2e}  "
                  f"flagged={g[i][2]}/{g[i][3]}  network_rhythm={net}")
        print(f"   network rhythm in {k_} of {len(d['conditions'])} conditions")


# ==============================================================================
# PREREG3 (frozen 2026-12-13): rate-matched controls for the E->I knockout.
#   ei_poisson  E->I weight zero; every interneuron gets PR3_NIN independent
#               Poisson inputs at r(tau), each adding the intact E->I weight to ge
#   ei_current  E->I weight zero; interneuron constant current raised to I*(tau)
#               from the calibration job (seeds 390-394)
# r(tau) and the calibration target come from pr2_none.json (seeds 300-304).
# ==============================================================================
PR3_SEEDS = [400, 401, 402, 403, 404]
PR3_CAL_SEEDS = [390, 391, 392, 393, 394]
PR3_NIN = 64                       # 320 * 0.20, the mean E->I in-degree
PR3_I_LO, PR3_I_HI = 120.0, 480.0  # pA, bisection bracket
PR3_STEPS, PR3_TOL = 12, 0.10
PR3_XBAND = (10.0, 90.0)           # exploratory band for the I->I knockout
PR3_CONDS = ["none", "ei", "ei_poisson", "ei_current", "ii"]
_ORIG_NETWORK = V.Network
_ORIG_I_INT = V.I_DRIVE_INT_LIF


def _pr3_reference():
    """tau -> (median rate_E, median rate_I) of the intact network, seeds 300-304."""
    d = json.load(open(os.path.join(HERE, "pr2_none.json")))
    assert d["seeds"] == PR2_SEEDS and d["cond"] == "none"
    ref = {}
    for t in d["tau"]:
        g = [r for r in d["runs"] if r["tau"] == t and "silent" not in r]
        ref[t] = (float(np.median([r["rate_e"] for r in g])),
                  float(np.median([r["rate_i"] for r in g])))
    return ref


def _install_poisson(rate_hz):
    """Wrap ca1_v2.Network so the interneuron group (2nd object passed by
    build_and_run) also receives the replacement Poisson input."""
    from brian2 import PoissonInput, Hz
    w_ei = _ORIG_SCALED(320, 80, V.P_EE_BASE, V.P_EI_BASE, V.P_IE_BASE, V.P_II_BASE)[1]

    def net(*objs):
        inh = objs[1]
        assert len(inh) == 80, "expected the interneuron group as 2nd Network object"
        P = PoissonInput(inh, "ge", N=PR3_NIN, rate=rate_hz * Hz, weight=w_ei)
        return _ORIG_NETWORK(*objs, P)
    V.Network = net


def _pr3_setup(cond, tg, ref, cal):
    """Install everything a condition needs for one tau. Returns False to skip."""
    from brian2 import pA
    V.Network = _ORIG_NETWORK
    V.I_DRIVE_INT_LIF = _ORIG_I_INT
    install_knockout({"none": "none", "ii": "ii"}.get(cond, "ei"))
    if cond == "ei_poisson":
        _install_poisson(ref[tg][0])
    elif cond == "ei_current":
        istar = cal["I_star_pA"].get(str(tg))
        if istar is None:
            return False
        V.I_DRIVE_INT_LIF = istar * pA
    return True


def _pr3_teardown():
    V.Network = _ORIG_NETWORK
    V.I_DRIVE_INT_LIF = _ORIG_I_INT
    install_knockout("none")


def _pr3_kw(tg, sd):
    return dict(int_model="lif", tau_gaba=tg * ms, p_ie=V.P_IE_BASE, p_ee=V.P_EE_BASE,
                p_ei=V.P_EI_BASE, p_ii=V.P_II_BASE, normalize=True, seed_val=sd)


def job_cal3(args):
    """Bisection on the interneuron constant current in the ei network until the
    median interneuron rate (seeds 390-394) is within 10% of the intact target."""
    from brian2 import pA
    ref = _pr3_reference()
    print_version_banner({"job": "cal3 (PREREG3 calibration, simulation only)",
                          "seeds": PR3_CAL_SEEDS,
                          "bracket": f"{PR3_I_LO:g}-{PR3_I_HI:g} pA",
                          "tolerance": PR3_TOL, "max steps": PR3_STEPS})
    install_knockout("ei")
    out = {"I_star_pA": {}, "history": {}, "target": {}}

    def rate_at(tg, cur):
        V.I_DRIVE_INT_LIF = cur * pA
        rs = []
        for sd in PR3_CAL_SEEDS:
            try:
                rs.append(float(V.build_and_run(320, 80, **_pr3_kw(tg, sd))["rate_i"]))
            except AssertionError:
                rs.append(0.0)
        return float(np.median(rs))
    try:
        for tg in TAU_GRID:
            target = ref[tg][1]; hist = []; found = None
            r_hi = rate_at(tg, PR3_I_HI); hist.append((PR3_I_HI, r_hi))
            if abs(r_hi - target) / target <= PR3_TOL:
                found = PR3_I_HI
            elif r_hi > target:
                lo, hi = PR3_I_LO, PR3_I_HI
                for _ in range(PR3_STEPS):
                    mid = 0.5 * (lo + hi)
                    r = rate_at(tg, mid); hist.append((mid, r))
                    if abs(r - target) / target <= PR3_TOL:
                        found = mid; break
                    if r > target:
                        hi = mid
                    else:
                        lo = mid
            out["I_star_pA"][str(tg)] = found
            out["history"][str(tg)] = hist; out["target"][str(tg)] = target
            print(f"  tau={tg:>2}ms target rate_I={target:5.1f}  " +
                  " ".join(f"[{c:6.1f}pA->{r:5.1f}]" for c, r in hist) +
                  f"  I*={'not calibrated' if found is None else f'{found:.1f} pA'}",
                  flush=True)
    finally:
        _pr3_teardown()
    path = os.path.join(HERE, "pr3_cal.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"\nwrote {path}")


def job_run3(args):
    cond = args.cond
    ref = _pr3_reference()
    cal = None
    if cond == "ei_current":
        cal = json.load(open(os.path.join(HERE, "pr3_cal.json")))
    print_version_banner({"job": f"run3 {cond} (PREREG3)", "band": "20-90 Hz",
                          "seeds": PR3_SEEDS, "N_surr (jitter, shift)": PR2_NSURR})
    print()
    out = {"cond": cond, "n_surr": PR2_NSURR, "tau": TAU_GRID, "seeds": PR3_SEEDS,
           "skipped_tau": [], "runs": []}
    ci = PR3_CONDS.index(cond)
    try:
        for tg in TAU_GRID:
            if not _pr3_setup(cond, tg, ref, cal):
                out["skipped_tau"].append(tg)
                print(f"  tau={tg:>2}ms: not calibrated, skipped", flush=True)
                continue
            for sd in PR3_SEEDS:
                kw = _pr3_kw(tg, sd); kw.pop("seed_val")
                rec = _measure(320, 80, sd, 100_000_000 * (ci + 1) + 10_000 * tg + sd, **kw)
                rec["tau"] = tg
                if cond == "ii" and "silent" not in rec:
                    rec.update(_pr3_xband(tg, sd, kw))
                out["runs"].append(rec); _pr2_line(f"tau={tg:>2}ms", rec)
    finally:
        _pr3_teardown()
    path = os.path.join(HERE, f"pr3_{cond}.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"\nwrote {path}")


def _pr3_xband(tg, sd, kw):
    """Exploratory: the same run's statistic in 10-90 Hz (re-simulated, same seed)."""
    r, (te, ie), _ = _run_ids(320, 80, seed_val=sd, **kw)
    g = test_rhythm(r["spikes_e"], r["n_exc"], r["T"], band=PR3_XBAND, n_surr=200,
                    method="jitter", seed=sd, drive_hz=DRIVE_HZ)
    rng = np.random.default_rng(900_000_000 + 10_000 * tg + sd)
    _, _, xn, xp = _shift_test(te, ie, 320, r["T"], PR3_XBAND, 200, rng)
    return dict(x_fpk=g["fpk"], x_obs_db=g["obs_db"], x_p_jit=g["p"],
                x_p_shift=xp, x_shift_null=xn, x_rate_e=float(r["rate_e"]))


def _pr3_presence(data):
    """PREREG2 Tier 1 with the Holm family kept at 8: a skipped tau counts as p = 1."""
    n = data["n_surr"]
    taus = [t for t in data["tau"] if t not in data.get("skipped_tau", [])]
    g = {t: _pr2_group([r for r in data["runs"] if r["tau"] == t], n) for t in taus}
    pad = [1.0] * (len(data["tau"]) - len(taus))
    hj = holm([g[t][0] for t in taus] + pad); hs = holm([g[t][1] for t in taus] + pad)
    out = {}
    for i, t in enumerate(taus):
        ok = not (g[t][3] and g[t][2] > g[t][3] / 2)
        out[t] = dict(pj=hj[i], ps=hs[i], flagged=g[t][2], live=g[t][3],
                      silent=g[t][4] - g[t][3], screens_ok=ok,
                      net=bool(hj[i] < ALPHA and hs[i] < ALPHA and ok and g[t][3] > 0))
    return out


def job_analyze3(args):
    def load(k):
        p = os.path.join(HERE, f"pr3_{k}.json")
        return json.load(open(p)) if os.path.exists(p) else None
    print(f"Frozen rules: PREREG3_control_2026-12-13.md   band = 20-90 Hz   alpha = {ALPHA}\n")
    D = {k: load(k) for k in PR3_CONDS}
    ref = _pr3_reference()
    P = {}
    for k in PR3_CONDS:
        if D[k]:
            P[k] = _pr3_presence(D[k])
            print(f"[{k}] per tau: Holm-corrected Stouffer p for each null, screen, presence")
            for t, v in P[k].items():
                print(f"  tau={t:>2}  p_jit={v['pj']:.2e}  p_shift={v['ps']:.2e}  "
                      f"flagged={v['flagged']}/{v['live']}  silent={v['silent']}  present={v['net']}")
            if D[k].get("skipped_tau"):
                print(f"  not calibrated, not run: tau = {D[k]['skipped_tau']}")
            print()

    print("MANIPULATION CHECK (median over seeds; reference = intact, seeds 300-304)")
    print(f"  {'tau':>3} {'ref E':>6} {'ref I':>6} | " +
          " | ".join(f"{k:>12} E/I" for k in PR3_CONDS if D[k]))
    for t in TAU_GRID:
        cells = []
        for k in PR3_CONDS:
            if not D[k]:
                continue
            g = [r for r in D[k]["runs"] if r["tau"] == t and "silent" not in r]
            cells.append(f"{np.median([r['rate_e'] for r in g]):7.1f}/{np.median([r['rate_i'] for r in g]):5.1f}   "
                         if g else f"{'-':>16}")
        print(f"  {t:>3} {ref[t][0]:6.1f} {ref[t][1]:6.1f} | " + " | ".join(cells))
    print()

    if "none" not in P:
        return
    R = [t for t, v in P["none"].items() if v["net"]]
    print(f"VERDICTS.  R (tau where intact, seeds 400-404, is present) = {R}")
    if len(R) < 3:
        print("  |R| < 3: stop, no verdict."); return

    def marg(d, t):
        return {r["seed"]: r["obs_db"] - r["shift_null"] for r in d["runs"]
                if r["tau"] == t and "silent" not in r}
    verdict = {}
    for k in ("ei", "ei_poisson", "ei_current", "ii"):
        if k not in P:
            continue
        Rk = [t for t in R if t in P[k]]
        cls = []
        for t in Rk:
            mi, mk = marg(D["none"], t), marg(D[k], t)
            common = sorted(set(mi) & set(mk))
            med = float(np.median(list(mi.values())))
            if common:
                drop = float(np.median([mi[s_] - mk[s_] for s_ in common])); big = drop >= 0.5 * med
            else:
                drop, big = float("nan"), True
            pr = P[k][t]["net"]
            c = ("weakened" if big else "survives") if pr else ("gone" if big else "inconclusive")
            cls.append(c)
            print(f"  {k:<11} tau={t:>2}  present={str(pr):<5}  intact margin={med:5.2f} dB  "
                  f"paired drop={drop:5.2f} dB ({100 * drop / med:4.0f}%)  -> {c}")
        if len(Rk) < 3:
            verdict[k] = "no verdict (fewer than 3 tau in R were run)"
        else:
            verdict[k] = next((c for c in ("survives", "weakened", "gone", "inconclusive")
                               if cls.count(c) > len(Rk) / 2), "mixed")
        print(f"  sweep verdict ({k}): {verdict[k]}   " +
              ", ".join(f"{c}={cls.count(c)}" for c in ("survives", "weakened", "gone", "inconclusive")) + "\n")

    if "ei" in verdict:
        gate = verdict["ei"] in ("gone", "weakened")
        print(f"REPLICATION GATE: ei on seeds 400-404 is '{verdict['ei']}' -> "
              f"{'controls are interpreted' if gate else 'PREREG2 verdict did not replicate; no control is interpreted'}")
        if gate and "ei_poisson" in verdict:
            reading = {
                "gone": "loss of synchrony attributed to the loop being cut; PING attribution stands with respect to this confound",
                "survives": "synchrony returns without the E->I loop; the knockout's 'gone' is attributed to the operating point; PING attribution from the knockout is withdrawn",
                "weakened": "E->I timing contributes to synchrony but is not shown to be necessary; no PING attribution from the knockout",
            }.get(verdict["ei_poisson"], "no conclusion")
            print(f"PRIMARY CONTROL (ei_poisson = {verdict['ei_poisson']}): {reading}")
            if "ei_current" in verdict:
                agree = verdict["ei_current"] == verdict["ei_poisson"]
                print(f"SECONDARY CONTROL (ei_current = {verdict['ei_current']}): "
                      f"{'agrees with' if agree else 'DISAGREES with'} the primary control")
    if D["ii"]:
        print("\nEXPLORATORY (no verdict): I->I knockout, peak in 20-90 Hz vs 10-90 Hz")
        for t in TAU_GRID:
            g = [r for r in D["ii"]["runs"] if r["tau"] == t and "x_fpk" in r]
            if g:
                print(f"  tau={t:>2}  median peak 20-90: {np.median([r['fpk'] for r in g]):5.1f} Hz   "
                      f"10-90: {np.median([r['x_fpk'] for r in g]):5.1f} Hz   "
                      f"seeds with 10-90 peak below 20 Hz: {sum(r['x_fpk'] < 20 for r in g)}/{len(g)}   "
                      f"seeds p_shift<.05 (10-90, N=200): {sum(r['x_p_shift'] < ALPHA for r in g)}/{len(g)}")


# ==============================================================================
# SENSITIVITY ANALYSIS for PREREG3 (2026-12-13, labelled, not pre-registered).
# The synthetic validation showed that the uniform shift null is miscalibrated
# when cells are tightly locked to the 6 Hz drive, and that a shift by a whole
# number of drive periods is not. This job re-simulates the PREREG3 conditions
# on the same seeds (the simulation is deterministic, so the earlier numbers
# must come back unchanged) and adds the theta-preserving shift null and a
# measure of theta locking. It does not change any PREREG3 verdict.
# ==============================================================================
def _shift_theta_test(t, ids, n, T, band, n_surr, rng):
    import spectral_null as S
    fs = 1.0 / S.DT_S
    period = 1.0 / DRIVE_HZ
    n_per = int(round(T / period))
    assert abs(n_per * period - T) < 1e-9, "recording is not a whole number of drive periods"

    def stat(tt):
        f, P = S.psd(S.pop_rate(tt, n, T), fs)
        return S.prominence_notched(f, P, band, DRIVE_HZ)[0]
    obs = stat(t)
    null = np.empty(n_surr)
    for k in range(n_surr):
        off = rng.integers(0, n_per, size=n) * period
        null[k] = stat(np.mod(t + off[ids], T))
    return float(obs), float(null.mean()), float((1 + np.sum(null >= obs)) / (n_surr + 1))


def _theta_locking(t, ids, n):
    """Vector strength of spikes relative to the 6 Hz drive: pooled over the
    population, and the median over cells with at least 10 spikes."""
    ph = np.exp(2j * np.pi * DRIVE_HZ * t)
    pooled = float(np.abs(ph.mean())) if len(t) else float("nan")
    per = [np.abs(ph[ids == c].mean()) for c in range(n) if np.sum(ids == c) >= 10]
    return pooled, (float(np.median(per)) if per else float("nan"))


def job_sens3(args):
    cond = args.cond
    ref = _pr3_reference()
    cal = json.load(open(os.path.join(HERE, "pr3_cal.json"))) if cond == "ei_current" else None
    old = json.load(open(os.path.join(HERE, f"pr3_{cond}.json")))
    old = {(r["tau"], r["seed"]): r for r in old["runs"]}
    print_version_banner({"job": f"sens3 {cond} (sensitivity analysis, not pre-registered)",
                          "band": "20-90 Hz", "seeds": PR3_SEEDS,
                          "N_surr (jitter, shift, shift_theta)": PR2_NSURR})
    print()
    out = {"cond": cond, "n_surr": PR2_NSURR, "tau": TAU_GRID, "seeds": PR3_SEEDS,
           "skipped_tau": [], "runs": []}
    ci = PR3_CONDS.index(cond); bad = 0
    try:
        for tg in TAU_GRID:
            if not _pr3_setup(cond, tg, ref, cal):
                out["skipped_tau"].append(tg); continue
            for sd in PR3_SEEDS:
                kw = _pr3_kw(tg, sd); kw.pop("seed_val")
                r, (te, ie), (ti, ii_) = _run_ids(320, 80, seed_val=sd, **kw)
                g = test_rhythm(r["spikes_e"], r["n_exc"], r["T"], band=PR2_BAND,
                                n_surr=PR2_NSURR, method="jitter", seed=sd, drive_hz=DRIVE_HZ)
                rng = np.random.default_rng(100_000_000 * (ci + 1) + 10_000 * tg + sd)
                oe, fe, ne_, pe = _shift_test(te, ie, 320, r["T"], PR2_BAND, PR2_NSURR, rng)
                rng2 = np.random.default_rng(700_000_000 + 100_000 * ci + 1_000 * tg + sd)
                ot, nt_, pt = _shift_theta_test(te, ie, 320, r["T"], PR2_BAND, PR2_NSURR, rng2)
                vp, vc = _theta_locking(te, ie, 320)
                vpi, vci = _theta_locking(ti, ii_, 80)
                rec = dict(tau=tg, seed=sd, rate_e=float(r["rate_e"]), rate_i=float(r["rate_i"]),
                           p_jit=g["p"], obs_db=g["obs_db"], fpk=g["fpk"], band_edge=g["band_edge"],
                           p_shift=pe, shift_null=ne_, p_shift_theta=pt, shift_theta_null=nt_,
                           vs_e_pooled=vp, vs_e_cell=vc, vs_i_pooled=vpi, vs_i_cell=vci)
                o = old.get((tg, sd))
                same = bool(o and abs(o["obs_db"] - rec["obs_db"]) < 1e-9
                            and abs(o["p_jit"] - rec["p_jit"]) < 1e-12
                            and abs(o["p_shift"] - rec["p_shift"]) < 1e-12)
                rec["reproduces_pr3"] = same; bad += (not same)
                out["runs"].append(rec)
                print(f"  tau={tg:>2}ms seed={sd} rate_E={rec['rate_e']:5.1f} obs={rec['obs_db']:5.2f} "
                      f"p_jit={rec['p_jit']:.3f} p_shift={pe:.3f} p_shift_theta={pt:.3f} "
                      f"theta locking E: pooled {vp:.2f}, per cell {vc:.2f}"
                      f"{'' if same else '   !! DIFFERS FROM pr3 JSON'}", flush=True)
    finally:
        _pr3_teardown()
    print(f"\n  runs that do not reproduce the PREREG3 numbers: {bad} of {len(out['runs'])}")
    path = os.path.join(HERE, f"sens3_{cond}.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"wrote {path}")


def job_sens3_analyze(args):
    def load(k):
        p = os.path.join(HERE, f"sens3_{k}.json")
        return json.load(open(p)) if os.path.exists(p) else None
    D = {k: load(k) for k in PR3_CONDS}
    print("SENSITIVITY ANALYSIS (not pre-registered): PREREG3 conditions, seeds 400-404,")
    print("uniform shift null versus theta-preserving shift null.\n")
    n = PR2_NSURR

    def pres(d, key):
        taus = [t for t in d["tau"] if t not in d["skipped_tau"]]
        gs = {t: [r for r in d["runs"] if r["tau"] == t] for t in taus}
        pad = [1.0] * (len(d["tau"]) - len(taus))
        hj = holm([stouffer([clip_p(r["p_jit"], n) for r in gs[t]]) for t in taus] + pad)
        hs = holm([stouffer([clip_p(r[key], n) for r in gs[t]]) for t in taus] + pad)
        return {t: (hj[i], hs[i], bool(hj[i] < ALPHA and hs[i] < ALPHA and
                                       sum(bool(r["band_edge"]) for r in gs[t]) <= len(gs[t]) / 2))
                for i, t in enumerate(taus)}
    for k in PR3_CONDS:
        if not D[k]:
            continue
        d = D[k]
        print(f"[{k}]  runs not reproducing PREREG3: {sum(not r['reproduces_pr3'] for r in d['runs'])} of {len(d['runs'])}")
        a, b = pres(d, "p_shift"), pres(d, "p_shift_theta")
        for t in a:
            g = [r for r in d["runs"] if r["tau"] == t]
            print(f"  tau={t:>2}  shift p={a[t][1]:.2e} present={str(a[t][2]):<5} | "
                  f"shift_theta p={b[t][1]:.2e} present={str(b[t][2]):<5} | "
                  f"theta locking E pooled {np.median([r['vs_e_pooled'] for r in g]):.2f}, "
                  f"per cell {np.median([r['vs_e_cell'] for r in g]):.2f}")
        print()
    if not D["none"]:
        return
    for key, nullkey, lab in (("p_shift", "shift_null", "uniform shift (as pre-registered)"),
                              ("p_shift_theta", "shift_theta_null", "theta-preserving shift")):
        P0 = pres(D["none"], key); R = [t for t, v in P0.items() if v[2]]
        print(f"VERDICTS with the {lab}.  R = {R}")
        for k in PR3_CONDS[1:]:
            if not D[k]:
                continue
            Pk = pres(D[k], key); cls = []
            for t in [t for t in R if t in Pk]:
                mi = {r["seed"]: r["obs_db"] - r[nullkey] for r in D["none"]["runs"] if r["tau"] == t}
                mk = {r["seed"]: r["obs_db"] - r[nullkey] for r in D[k]["runs"] if r["tau"] == t}
                med = float(np.median(list(mi.values())))
                drop = float(np.median([mi[s_] - mk[s_] for s_ in mi if s_ in mk])); big = drop >= 0.5 * med
                cls.append(("weakened" if big else "survives") if Pk[t][2] else ("gone" if big else "inconclusive"))
            v = next((c for c in ("survives", "weakened", "gone", "inconclusive")
                      if cls.count(c) > len(cls) / 2), "mixed") if len(cls) >= 3 else "no verdict"
            print(f"  {k:<11} {v:<12} " + ", ".join(f"{c}={cls.count(c)}" for c in
                                                   ("survives", "weakened", "gone", "inconclusive")))
        print()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="job", required=True)
    a = sub.add_parser("ping")
    a.add_argument("--knockout", choices=["none", "ii", "ei"], required=True)
    a.add_argument("--band", nargs=2, type=float, metavar=("LO", "HI"))
    b = sub.add_parser("table2")
    b.add_argument("--seeds", nargs="+", type=int, default=list(V.SEEDS))
    c = sub.add_parser("c2")
    c.add_argument("--tau", nargs="+", type=int, default=[24])
    sub.add_parser("analyze")
    r2 = sub.add_parser("run2")
    r2.add_argument("--cond", required=True,
                    choices=["none", "ii", "ei", "small_base", "small_cv", "table2"])
    sub.add_parser("analyze2")
    sub.add_parser("cal3")
    r3 = sub.add_parser("run3")
    r3.add_argument("--cond", required=True, choices=PR3_CONDS)
    sub.add_parser("analyze3")
    s3 = sub.add_parser("sens3")
    s3.add_argument("--cond", required=True, choices=PR3_CONDS)
    sub.add_parser("sens3_analyze")
    sh = sub.add_parser("shift")
    sh.add_argument("--knockout", choices=["none", "ii", "ei"], required=True)
    sh.add_argument("--n", type=int, default=200)
    args = ap.parse_args()
    {"ping": job_ping, "table2": job_table2, "c2": job_c2,
     "analyze": job_analyze, "shift": job_shift, "run2": job_run2,
     "analyze2": job_analyze2, "cal3": job_cal3, "run3": job_run3,
     "analyze3": job_analyze3, "sens3": job_sens3,
     "sens3_analyze": job_sens3_analyze}[args.job](args)


if __name__ == "__main__":
    main()
