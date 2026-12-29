"""Ground-truth validation of the shift null on synthetic spike trains.

No network is simulated. Spike trains with a known amount of between-cell
synchrony are generated, and the same statistic used in the follow-up runs
(comb-notched peak prominence of the population rate, 20-90 Hz, from the
archived spectral_null.py) is tested against two surrogates:

  shift        each cell's train circularly shifted by an independent offset
               drawn uniformly from [0, T)            (the null used so far)
  shift_theta  the same, but the offset is a whole number of drive periods,
               so every cell keeps its phase relative to the 6 Hz drive

For each scenario the script reports the fraction of datasets with p < .05:
the false-positive rate where the ground truth has no gamma synchrony, and the
power where it has.

usage:  python3 shift_null_validation.py [--datasets 300] [--surr 200] [--quick]
"""
import argparse, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, next(p for p in (os.path.join(HERE, "..", "v2"), os.path.join(HERE, "..", "github_upload", "v2"))
                        if os.path.isdir(p)))
import spectral_null as S                                   # noqa: E402

BAND, DRIVE, T, N = (20.0, 90.0), 6.0, 20.0, 320
FS = 1.0 / S.DT_S
PERIOD = 1.0 / DRIVE


def stat(t):
    f, P = S.psd(S.pop_rate(t, N, T), FS)
    return S.prominence_notched(f, P, BAND, DRIVE)[0]


# ------------------------------------------------------------------ generators
def theta_rate(depth):
    """Rate profile shared by every cell: 1 + depth * sin(2 pi 6 t), on a fine grid."""
    return lambda t: 1.0 + depth * np.sin(2 * np.pi * DRIVE * t)


def poisson_cells(rng, rate, depth):
    """Independent Poisson cells sharing the theta rate profile (thinning)."""
    lam = rate * (1 + depth)
    n = rng.poisson(lam * T * N)
    t = rng.uniform(0, T, n); ids = rng.integers(0, N, n)
    keep = rng.uniform(0, 1 + depth, n) < theta_rate(depth)(t)
    return t[keep], ids[keep]


def regular_cells(rng, rate, shape, depth=0.0):
    """Each cell fires regularly (gamma-distributed ISI, CV = 1/sqrt(shape)) with
    its own random phase. With depth > 0 the trains are time-warped by the shared
    theta profile, so every cell is also theta-modulated. No cell-to-cell gamma
    synchrony by construction."""
    ts, ids = [], []
    for c in range(N):
        k = int(rate * T * 1.6) + 20
        s = np.cumsum(rng.gamma(shape, 1.0 / (shape * rate), k)) - rng.uniform(0, 1.0 / rate)
        s = s[(s >= 0) & (s < T)]
        if depth:
            # warp operational time s -> real time t with dt/ds = 1 / (1 + depth sin)
            grid = np.linspace(0, T, 40001)
            cum = grid - depth * (np.cos(2 * np.pi * DRIVE * grid) - 1) / (2 * np.pi * DRIVE)
            s = np.interp(s, cum, grid)
            s = s[s < T]
        ts.append(s); ids.append(np.full(len(s), c))
    return np.concatenate(ts), np.concatenate(ids)


def theta_volleys(rng, sigma_ms):
    """Every cell fires once per drive cycle, jittered around the same phase.
    Tight locking to the drive, no gamma."""
    cyc = np.arange(0, T, PERIOD)
    t = (cyc[None, :] + 0.5 * PERIOD + rng.normal(0, sigma_ms / 1000.0, (N, len(cyc)))).ravel()
    ids = np.repeat(np.arange(N), len(cyc))
    keep = (t >= 0) & (t < T)
    return t[keep], ids[keep]


def add_gamma(rng, t, ids, frac, f_gamma=40.0, sigma_ms=3.0):
    """Ground-truth synchrony: move a fraction of all spikes onto shared volley
    times at f_gamma (nearest volley, Gaussian jitter). Rates are unchanged."""
    if frac <= 0:
        return t, ids
    pick = rng.uniform(size=len(t)) < frac
    v = np.round(t[pick] * f_gamma) / f_gamma + rng.normal(0, sigma_ms / 1000.0, pick.sum())
    t = t.copy(); t[pick] = np.mod(v, T)
    return t, ids


SCENARIOS = {
    # name: (builder, has_synchrony)
    "H0 poisson 6 Hz, theta depth 0.5":      (lambda r: poisson_cells(r, 6.0, 0.5), False),
    "H0 regular 25 Hz, no theta":            (lambda r: regular_cells(r, 25.0, 20.0), False),
    "H0 regular 25 Hz, theta depth 0.3":     (lambda r: regular_cells(r, 25.0, 20.0, 0.3), False),
    "H0 theta volleys, jitter 5 ms":         (lambda r: theta_volleys(r, 5.0), False),
    "H0 theta volleys, jitter 2 ms":         (lambda r: theta_volleys(r, 2.0), False),
}
for fr in (0.02, 0.05, 0.10, 0.20):
    SCENARIOS[f"H1 poisson 6 Hz theta 0.5 + {int(fr*100)}% spikes on 40 Hz volleys"] = (
        lambda r, fr=fr: add_gamma(r, *poisson_cells(r, 6.0, 0.5), fr), True)
    SCENARIOS[f"H1 regular 25 Hz + {int(fr*100)}% spikes on 40 Hz volleys"] = (
        lambda r, fr=fr: add_gamma(r, *regular_cells(r, 25.0, 20.0), fr), True)
    SCENARIOS[f"H1 theta volleys 5 ms + {int(fr*100)}% spikes on 40 Hz volleys"] = (
        lambda r, fr=fr: add_gamma(r, *theta_volleys(r, 5.0), fr), True)


def p_value(t, ids, n_surr, rng, theta_locked):
    obs = stat(t)
    ge = 0
    for _ in range(n_surr):
        if theta_locked:
            off = rng.integers(0, int(round(T / PERIOD)), N) * PERIOD
        else:
            off = rng.uniform(0, T, N)
        ge += stat(np.mod(t + off[ids], T)) >= obs
    return (1 + ge) / (n_surr + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", type=int, default=300)
    ap.add_argument("--surr", type=int, default=200)
    ap.add_argument("--quick", action="store_true", help="tiny run to check the code")
    a = ap.parse_args()
    if a.quick:
        a.datasets, a.surr = 6, 19
    S.print_version_banner({"job": "shift null validation (synthetic, no network)",
                            "datasets per scenario": a.datasets, "surrogates": a.surr,
                            "cells": N, "T (s)": T, "band": "20-90 Hz"})
    out = {"datasets": a.datasets, "surr": a.surr, "scenarios": {}}
    print(f"\n  {'scenario':<62}{'shift':>9}{'shift_theta':>13}   (fraction of datasets with p < .05)")
    for si, (name, (build, sync)) in enumerate(SCENARIOS.items()):
        t0 = time.time(); ps = {"shift": [], "shift_theta": []}
        for d in range(a.datasets):
            rng = np.random.default_rng([2026, si, d])
            t, ids = build(rng)
            ps["shift"].append(p_value(t, ids, a.surr, rng, False))
            ps["shift_theta"].append(p_value(t, ids, a.surr, rng, True))
        fr = {k: float(np.mean(np.array(v) < 0.05)) for k, v in ps.items()}
        out["scenarios"][name] = {"synchrony": sync, "p": ps, "frac_sig": fr}
        print(f"  {name:<62}{fr['shift']:>9.3f}{fr['shift_theta']:>13.3f}   [{time.time()-t0:.0f} s]", flush=True)
    path = os.path.join(HERE, "shift_null_validation.json")
    if not a.quick:
        json.dump(out, open(path, "w"), indent=1); print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
