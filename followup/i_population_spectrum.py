"""Exploratory, NOT pre-registered. Is there a rhythm in the INTERNEURON population?
Conditions: none (intact), ei_poisson, ei_current (E->I removed, interneuron rate restored; I->I kept).
For each tau and seed 400-404: interneuron population-rate spectrum (80 cells), peak prominence in
20-90 Hz with drive harmonics notched, tested against shift and theta-preserving shift surrogates;
plus 20-90 Hz band power over the shift-surrogate mean. Does not change any registered result.
Two more conditions, ei_poisson_noii and ei_current_noii, are the same controls with the I->I weight
also set to zero, so the interneurons have no synaptic coupling left at all.
usage: python3 i_population_spectrum.py run --cond none|ei_poisson|ei_current|ei_poisson_noii|ei_current_noii [--smoke]
       python3 i_population_spectrum.py analyze"""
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

CONDS = ["none", "ei_poisson", "ei_current", "ei_poisson_noii", "ei_current_noii"]
NO_II = {"ei_poisson_noii": "ei_poisson", "ei_current_noii": "ei_current"}
NSURR, N_INH, BAND = 500, 80, (20.0, 90.0)


def measures(t, T):
    f, P = S.psd(S.pop_rate(t, N_INH, T), 1.0 / S.DT_S)
    prom, fpk, _ = S.prominence_notched(f, P, BAND, F.DRIVE_HZ)
    df = f[1] - f[0]
    ok = (np.abs(f - F.DRIVE_HZ * np.round(f / F.DRIVE_HZ)) > 4 * df) & (f >= BAND[0]) & (f <= BAND[1])
    return float(prom), float(fpk), float(P[ok].mean())


def zero_ii():
    """Zero the I->I weight on top of the knockout already installed."""
    inner = F.V.scaled_weights

    def knocked(*a, **k):
        w = list(inner(*a, **k))
        w[F._INDEX["ii"]] = 0.0 * w[F._INDEX["ii"]]
        return tuple(w)
    F.V.scaled_weights = knocked


def run(cond, smoke):
    ref = F._pr3_reference()
    setup_cond = NO_II.get(cond, cond)             # which PREREG3 condition to install first
    cal = json.load(open(os.path.join(HERE, "pr3_cal.json"))) if setup_cond == "ei_current" else None
    taus = [2, 16] if smoke else F.TAU_GRID
    seeds = [400] if smoke else F.PR3_SEEDS
    n_surr = 40 if smoke else NSURR
    cond_index = CONDS.index(cond)
    out = {"cond": cond, "n_surr": n_surr, "band": BAND, "runs": [], "skipped_tau": []}
    print(f"i_population_spectrum {cond} (exploratory, not pre-registered); {n_surr} surrogates per null")
    try:
        for tg in taus:
            if not F._pr3_setup(setup_cond, tg, ref, cal):
                out["skipped_tau"].append(tg); continue
            if cond in NO_II:
                zero_ii()
            for sd in seeds:
                kw = F._pr3_kw(tg, sd); kw.pop("seed_val")
                r, _e_spikes, (ti, idi) = F._run_ids(320, 80, seed_val=sd, **kw)
                T = float(r["T"]); rate_i = float(r["rate_i"])
                want = ref[tg][1]                    # intact interneuron rate at this tau (seeds 300-304)
                if cond in NO_II:                    # no I->I inhibition, so the rate must go UP, not match
                    assert rate_i > want, f"rate_I {rate_i:.1f} Hz did not rise above the intact {want:.1f} Hz"
                else:
                    assert abs(rate_i - want) <= 0.2 * want, \
                        f"rate_I {rate_i:.1f} Hz is not near the intact {want:.1f} Hz: condition not installed"
                prom, fpk, bp = measures(ti, T)
                rec = dict(tau=tg, seed=sd, rate_e=float(r["rate_e"]), rate_i=rate_i, n_spikes_i=int(len(ti)),
                           obs_db=prom, f_peak=fpk)
                for null_name, seed_base in (("shift", 1_100_000_000), ("shift_theta", 1_200_000_000)):
                    rng = np.random.default_rng(seed_base + 100_000 * cond_index + 1_000 * tg + sd)
                    sp, sb = np.empty(n_surr), np.empty(n_surr)
                    for k in range(n_surr):
                        if null_name == "shift":
                            off = rng.uniform(0, T, N_INH)
                        else:
                            off = rng.integers(0, int(round(T * F.DRIVE_HZ)), N_INH) / F.DRIVE_HZ
                        sp[k], _, sb[k] = measures(np.mod(ti + off[idi], T), T)
                    rec[f"{null_name}_p"] = float((1 + np.sum(sp >= prom)) / (n_surr + 1))
                    rec[f"{null_name}_margin"] = float(prom - sp.mean())
                    rec[f"{null_name}_band_db"] = float(10 * np.log10(bp / sb.mean()))
                    rec[f"{null_name}_band_p"] = float((1 + np.sum(sb >= bp)) / (n_surr + 1))
                out["runs"].append(rec)
                print(f"  tau={tg:>2} seed={sd} rate_I={rate_i:5.1f}  peak {prom:5.2f} dB at {fpk:5.1f} Hz  "
                      f"shift: margin {rec['shift_margin']:+5.2f} dB p {rec['shift_p']:.3f}   "
                      f"band 20-90: {rec['shift_band_db']:+5.2f} dB p {rec['shift_band_p']:.3f}", flush=True)
    finally:
        F._pr3_teardown()
    path = os.path.join(HERE, f"ipop_{cond}{'_smoke' if smoke else ''}.json")
    json.dump(out, open(path, "w"), indent=1); print("wrote", path)


def analyze():
    print("INTERNEURON POPULATION SPECTRUM (exploratory, not pre-registered). Seeds 400-404, 80 interneurons.")
    print("peak = notched peak prominence in 20-90 Hz; margin = peak minus surrogate mean; p = Stouffer over seeds,")
    print("then Holm over the tau values. band = 20-90 Hz power over surrogate mean. Medians over seeds.\n")
    for cond in CONDS:
        p = os.path.join(HERE, f"ipop_{cond}.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p)); taus = sorted({r["tau"] for r in d["runs"]})
        for null_name in ("shift", "shift_theta"):
            ps = [F.stouffer([F.clip_p(r[f"{null_name}_p"], d["n_surr"]) for r in d["runs"] if r["tau"] == tg]) for tg in taus]
            ph = F.holm(ps)
            print(f"[{cond}]  null = {null_name}")
            for tg, pa in zip(taus, ph):
                g = [r for r in d["runs"] if r["tau"] == tg]
                med = lambda key: float(np.median([r[key] for r in g]))
                pb = F.stouffer([F.clip_p(r[f"{null_name}_band_p"], d["n_surr"]) for r in g])
                print(f"  tau={tg:>2}  rate_I {med('rate_i'):5.1f}  peak {med('obs_db'):5.2f} dB at {med('f_peak'):5.1f} Hz  "
                      f"margin {med(null_name + '_margin'):+5.2f} dB  Holm p {pa:.1e}  "
                      f"{'PEAK' if pa < 0.05 else 'no peak'}   band {med(null_name + '_band_db'):+5.2f} dB (p {pb:.1e})")
            print()


if __name__ == "__main__":
    if ARGV and ARGV[0] == "run":
        run(ARGV[ARGV.index("--cond") + 1], "--smoke" in ARGV)
    elif ARGV and ARGV[0] == "analyze":
        analyze()
    else:
        print(__doc__)
