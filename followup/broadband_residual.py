"""Exploratory, NOT pre-registered. Broadband synchrony left after a knockout.
For each PREREG3 condition, tau and seed (400-404): mean population-rate power in sub-bands
(drive harmonics +-4 bins skipped), compared with shift and theta-preserving shift surrogates.
Does not change any registered result.
usage: python3 broadband_residual.py run --cond none|ei|ei_poisson|ei_current|ii [--smoke]
       python3 broadband_residual.py run --cond ei_poisson_noie|ei_poisson_noee|ei_poisson_noie_noee [--smoke]
       python3 broadband_residual.py analyze
The three extra conditions are the Poisson control (E->I removed, interneurons driven by Poisson input)
with I->E, E->E, or both also set to zero weight. They have no PREREG3 counterpart."""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARGV = sys.argv[1:]
sys.argv = [sys.argv[0]]
sys.path.insert(0, HERE)
sys.path.insert(0, next(p for p in (os.path.join(HERE, "..", "v2"), os.path.join(HERE, "..", "github_upload", "v2"))
                        if os.path.isdir(p)))
import followup_runs as F          # noqa: E402
import spectral_null as S          # noqa: E402

EXTRA = {"ei_poisson_noie": ("ie",), "ei_poisson_noee": ("ee",), "ei_poisson_noie_noee": ("ie", "ee")}
ALL_CONDS = list(F.PR3_CONDS) + list(EXTRA)


def also_zero(paths):
    """Zero more pathway weights on top of whatever knockout is installed."""
    inner = F.V.scaled_weights

    def knocked(*a, **k):
        w = list(inner(*a, **k))
        for p in paths:
            w[F._INDEX[p]] = 0.0 * w[F._INDEX[p]]
        return tuple(w)
    F.V.scaled_weights = knocked


BANDS = {"20-30": (20.0, 30.0), "30-45": (30.0, 45.0), "45-90": (45.0, 90.0), "20-90": (20.0, 90.0)}
NSURR, N = 500, 320


def band_power(f, P):
    df = f[1] - f[0]
    ok = np.abs(f - F.DRIVE_HZ * np.round(f / F.DRIVE_HZ)) > 4 * df
    return {k: float(P[ok & (f >= a) & (f <= b)].mean()) for k, (a, b) in BANDS.items()}


def run(cond, smoke):
    ref = F._pr3_reference()
    cal = json.load(open(os.path.join(HERE, "pr3_cal.json"))) if cond == "ei_current" else None
    base = "ei_poisson" if cond in EXTRA else cond
    old = {} if cond in EXTRA else {(r["tau"], r["seed"]): r for r in
                                    json.load(open(os.path.join(HERE, f"pr3_{cond}.json")))["runs"]}
    taus = [4] if smoke else F.TAU_GRID
    seeds = [400] if smoke else F.PR3_SEEDS
    ci = ALL_CONDS.index(cond)
    out = {"cond": cond, "n_surr": NSURR, "bands": BANDS, "runs": [], "skipped_tau": []}
    bad = 0
    print(f"broadband_residual {cond} (exploratory, not pre-registered); {NSURR} surrogates per null")
    try:
        for tg in taus:
            if not F._pr3_setup(base, tg, ref, cal):
                out["skipped_tau"].append(tg); continue
            if cond in EXTRA:
                also_zero(EXTRA[cond])
            for sd in seeds:
                kw = F._pr3_kw(tg, sd); kw.pop("seed_val")
                r, (t, ids), _ = F._run_ids(320, 80, seed_val=sd, **kw)
                T = float(r["T"])
                sp = lambda tt: S.psd(S.pop_rate(tt, N, T), 1.0 / S.DT_S)
                f, P = sp(t)
                obs_db = float(S.prominence_notched(f, P, F.PR2_BAND, F.DRIVE_HZ)[0])
                same = True if cond in EXTRA else abs(old[(tg, sd)]["obs_db"] - obs_db) < 1e-9
                bad += (not same)
                ob = band_power(f, P)
                if base in ("ei_poisson", "ei_current"):      # the control must actually be installed
                    want = ref[tg][1]
                    assert abs(float(r["rate_i"]) - want) <= 0.2 * want, \
                        f"rate_I {float(r['rate_i']):.1f} Hz is not near the intact {want:.1f} Hz: control not installed"
                rec = dict(tau=tg, seed=sd, rate_e=float(r["rate_e"]), rate_i=float(r["rate_i"]), obs_db=obs_db,
                           reproduces_pr3=(None if cond in EXTRA else bool(same)))
                for name, rng_base in (("shift", 800_000_000), ("shift_theta", 900_000_000)):
                    rng = np.random.default_rng(rng_base + 100_000 * ci + 1_000 * tg + sd)
                    sur = {k: [] for k in BANDS}
                    for _ in range(NSURR):
                        off = rng.uniform(0, T, N) if name == "shift" else rng.integers(0, int(round(T * F.DRIVE_HZ)), N) / F.DRIVE_HZ
                        b = band_power(*sp(np.mod(t + off[ids], T)))
                        for k in BANDS:
                            sur[k].append(b[k])
                    for k in BANDS:
                        s = np.array(sur[k])
                        rec[f"{name}_db_{k}"] = float(10 * np.log10(ob[k] / s.mean()))
                        rec[f"{name}_p_{k}"] = float((1 + np.sum(s >= ob[k])) / (NSURR + 1))
                out["runs"].append(rec)
                print(f"  tau={tg:>2} seed={sd} rate_E={rec['rate_e']:5.1f} rate_I={rec['rate_i']:5.1f}  obs - shift mean (dB): "
                      + "  ".join(f"{k} {rec['shift_db_' + k]:+.2f} (p {rec['shift_p_' + k]:.3f})" for k in BANDS)
                      + ("" if same else "   !! DIFFERS FROM pr3 JSON"), flush=True)
    finally:
        F._pr3_teardown()
    print("  (no PREREG3 counterpart for this condition)" if cond in EXTRA else
          f"  runs that do not reproduce the PREREG3 obs_db: {bad} of {len(out['runs'])}")
    path = os.path.join(HERE, f"resid_{cond}{'_smoke' if smoke else ''}.json")
    json.dump(out, open(path, "w"), indent=1); print("wrote", path)


def analyze():
    print("BROADBAND RESIDUAL (exploratory, not pre-registered). Seeds 400-404.")
    print("Each cell: median over seeds of (observed band power / surrogate mean) in dB; Stouffer p across seeds.\n")
    for cond in ALL_CONDS:
        p = os.path.join(HERE, f"resid_{cond}.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        for null in ("shift", "shift_theta"):
            print(f"[{cond}]  null = {null}   not reproducing PREREG3: "
                  + ("n/a" if cond in EXTRA else f"{sum(not r['reproduces_pr3'] for r in d['runs'])} of {len(d['runs'])}"))
            for tg in sorted({r["tau"] for r in d["runs"]}):
                g = [r for r in d["runs"] if r["tau"] == tg]
                cells = []
                for k in BANDS:
                    med = np.median([r[f"{null}_db_{k}"] for r in g])
                    ps = F.stouffer([F.clip_p(r[f"{null}_p_{k}"], d["n_surr"]) for r in g])
                    cells.append(f"{k} Hz {med:+5.2f} dB (p {ps:.1e})")
                print(f"  tau={tg:>2}  rate_E {np.median([r['rate_e'] for r in g]):5.1f}"
                      + (f" rate_I {np.median([r['rate_i'] for r in g]):5.1f}" if "rate_i" in g[0] else "") + "   " + "   ".join(cells))
            print()


if __name__ == "__main__":
    if ARGV and ARGV[0] == "run":
        run(ARGV[ARGV.index("--cond") + 1], "--smoke" in ARGV)
    elif ARGV and ARGV[0] == "analyze":
        analyze()
    else:
        print(__doc__)
