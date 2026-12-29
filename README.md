# CA1 microcircuit simplification: which pathway a gamma-band peak requires

**Peilin Larry Zhong** · Shady Side Academy, Pittsburgh, PA

Code, pre-registrations, run logs and figures for *What survives the nulls? A pathway required for one peak, 20-90 Hz, in a reduced CA1 network* (Version 6).
Paper, all versions: [10.5281/zenodo.21272958](https://doi.org/10.5281/zenodo.21272958).

---

> **The current paper is Version 6.** It withdraws two conclusions of Version 5:
>
> - that the slope of period against GABA decay time shows a PING mechanism. The slope stays positive after the excitatory-to-inhibitory (E→I) pathway is removed.
> - that only 2 of the 5 configurations show a peak. That came from median p values. With new seeds and p values combined across seeds, all 5 do.
>
> **Version 1 concluded that gamma is absent from reduced CA1 models. That was wrong**, and Version 2 corrected it. The v1 code is kept unmodified so the correction can be checked; see [below](#what-was-wrong-in-v1).

## What Version 6 found

A network of 320 pyramidal cells and 80 interneurons, driven at 6 Hz, has a peak between 20 and 90 Hz in the spectrum of the summed pyramidal firing rate. Version 6 asks which pathway that peak requires.

It tests each peak against two nulls. **Jitter** moves every spike on its own by up to 25 ms, which removes fine synchrony between cells and also each cell's regular firing. **Shift** slides each cell's whole train by one offset, which removes synchrony between cells and keeps each cell's own firing pattern.

Number of GABA decay times (out of 8) with a significant peak, seeds 400-404:

| condition | jitter | shift | pyramidal rate (Hz) |
|---|---|---|---|
| intact | 8 | 8 | 8.4 to 3.3 |
| E→I removed | 7 | 2 | 30.9 to 19.3 |
| E→I removed, Poisson input restores interneuron rate | 1 | 1 | 8.9 to 3.3 |
| E→I removed, raised current restores interneuron rate | 0 | 0 | 8.4 to 3.7 |
| I→I removed (exploratory, rate not matched) | 8 | 7 | 6.1 to 0.2 |

- In this model the peak requires E→I, which is consistent with PING. Restoring the interneuron rate does not bring it back at most decay times.
- The two nulls disagree only when removing E→I has raised the pyramidal rate into the band. This comparison was made after the registered analysis.
- Nothing is concluded about I→I, because its removal was not rate-controlled.

## Reproducing Version 6

```bash
pip install -r requirements-frozen.txt     # exact versions
cd followup
python3 followup_runs.py analyze3          # verdicts from the saved results, no simulation
python3 make_figures.py                    # Figures 1, 3 and 4, from the saved results
python3 make_schematic.py                  # Figure 2, runs its own simulations
```

`followup_runs.py` imports the model and the statistic from `v2/` and stops if their SHA-256 hashes differ from the archived ones.

To run the simulations again, from `followup/`, in this order:

| step | command | rules fixed in |
|---|---|---|
| 1 | `followup_runs.py ping --knockout none --band 20 90`, then `ii`, then `ei`; then `analyze` | PREREG1: `PREREG_knockout_C9_2026-12-11.md` |
| 2 | `followup_runs.py run2` for each of its conditions; then `analyze2` | PREREG2: `PREREG2_shift_2026-12-12.md` |
| 3 | `followup_runs.py cal3`; `run3` for each of its conditions; then `analyze3` | PREREG3: `PREREG3_control_2026-12-13.md` |
| 4 | `followup_runs.py sens3` for each condition; then `sens3_analyze` | exploratory: drive-phase-preserving shift |
| 5 | `broadband_residual.py`, `i_population_spectrum.py` | exploratory |
| 6 | `shift_null_validation.py` | validation on synthetic spike trains |

`-h` after a job name lists its conditions. Each job writes over its own `.json` file in `followup/`, so work on a copy to keep the archived results. The `.log` files are the printed output of the archived runs.

The three pre-registrations are files frozen on the author's computer on 11, 12 and 13 December 2026. No public registry was used. PREREG1 is written partly in Chinese.

---

## What Versions 2 to 5 established about the statistic

In these models theta is imposed as a drive. If the population locks tightly to it, the drive's harmonics enter the gamma band and become the largest peak:

| | |
|---|---|
| Peak prominence on data with **no rhythm at all** | 5.62 ± 0.61 dB, not 0 |
| Gamma-free spike trains at σ ≤ 12 ms locking | 12–37 dB of "gamma", and a **surrogate null test calls them significant in 100% of datasets** |
| A **real** 40 / 55 / 68 Hz rhythm under tight locking | the raw statistic reports its peak at **30.0 Hz in every case** |


Screening the peak afterwards does not help, because the real rhythm was never the peak that was tested. The code removes the bins around each harmonic before taking the maximum, and Version 6 keeps that step. These demonstrations used the 30-80 Hz band and have not been repeated for 20-90 Hz. `followup/shift_null_validation.log` gives false-positive rates for the current band.

Two earlier readings of the period fit were withdrawn in Version 4: that its intercept is a loop delay, and that network size is what decides whether the rhythm appears.

To rerun the Version 2 to 5 analyses:

```bash
cd v2
pip install -r ../requirements-frozen.txt
bash run_all.sh                              # about 1.5 to 2 h
```

`run_all.sh` refuses to run if the source hashes do not match. Logs from two machines are in `results/`.

| file | what it does | runtime |
|---|---|---|
| `v2/spectral_null.py` | the statistic, the comb notch, the surrogates, and their validation (false-positive rate, power) | ~2 min |
| `v2/v1_diagnosis.py` | the four measurements the corrigendum rests on, computed from v1's own source | ~1 min |
| `v2/artifact_demo.py` | every artifact, on synthetic spike trains, **with no network at all** | ~9 min |
| `v2/ca1_v2.py` | the corrected CA1 microcircuit, and the positive control | ~17 min |
| `v2/ping_scaling_test.py` | the period-against-decay test. Version 6 no longer treats its slope as evidence for PING | ~35 min |
| `v2/make_figures.py` | the six figures, written to `figures/` | ~6 min |

One script sits outside the hash gate, deliberately:

| file | what it does | runtime |
|---|---|---|
| `v2/job_b_noise_matched.py` | **the fluctuation-matched networks of §3.8** — added in Version 4 | ~35 min |

It is not gated because it changes no gated computation. It imports `ca1_v2.build_and_run` and `ping_scaling_test.test_rhythm` **unchanged** and calls them with different connection probabilities. It asserts at import that every matched coefficient of variation equals its target to within 1e-9 and that every matched probability is below 1, and it refuses to let the 80 + 20 result be interpreted unless its unchanged 320 + 80 control passes first. That control reproduces the gated code's fit to the last digit, which is what licenses trusting the number beside it.

And three tools that check the work rather than doing it:

| file | what it does |
|---|---|
| `v2/audit_manuscript.py` | extracts every number in the manuscript, looks for it in the logs, **exits non-zero on any it cannot find**. It was written for Versions 2 to 5 and has not been run on Version 6. |
| `v2/compare_runs.py` | compares two runs on their numbers and verdicts, ignoring prose and timings. So a comment change does not require re-running an hour of simulation on a second machine to certify it. |
| `v2/semantic_hash.py` | fingerprints the AST rather than the source bytes: two files with the same semantic hash compute the same thing. |

---

## What was wrong in v1

All three are reproducible from `v1/CA1-simplification-v3.py`.

**C1 — the networks had no synapses.** One connection probability (2%) was applied to *every* pathway. But 2% is a fact about *pyramidal→pyramidal* connectivity in CA1; interneuron→pyramidal connectivity is an order of magnitude higher. Expected inhibitory→excitatory synapses in the 10-neuron nets: 2 × 8 × 0.02 = **0.32**. Realised, across v1's own seeds 100–104:

```
inhibitory -> excitatory synapses : [0, 0, 0, 0, 0]
TOTAL synapses in the whole network: [1, 0, 0, 3, 0]
```

It was ten uncoupled neurons sharing a 6 Hz drive. The sparsification arm removed connections from a network that had none.

**C2 — the interneurons never fired.** The hybrid network, whose entire purpose was to test whether detailed inhibitory kinetics recover gamma, drove its Hodgkin–Huxley interneurons at I = 1.0 µA/cm². Their rheobase is 6–7. They emitted **zero spikes**.

**C3 — the statistic had no null, and was the wrong statistic.** v1 reported prominence against an implicit null of 0 dB. The null is ~5.6 dB. And on a driven network the statistic reports the drive's harmonics rather than the gamma: v1's gamma peak sat at exactly **30.0 Hz in every single condition**, and 30 = 5 × 6 Hz.

**What survives from v1:** the single-neuron HH→LIF cost comparison, and the decision to work with prominence above a fitted aperiodic background rather than raw band power. v2 repairs that statistic rather than abandoning the idea behind it.

---

## Versioning: the paper and this code are numbered separately

| | numbering |
|---|---|
| **the paper** | Versions 1 to **6**, whole integers only |
| **this code** | v1.0, v1.1, v2.0, v2.1, v2.2, v3.0, v3.1, v4.0, **v6.0** |

The code's major number is the version of the paper it was written for. Version 5 changed no code and used v4.0, so there is no v5.0. The paper and the code have separate Zenodo records with separate DOIs.

## Citing

| | DOI |
|---|---|
| **paper, all versions** | [10.5281/zenodo.21272958](https://doi.org/10.5281/zenodo.21272958) |
| **code, all versions** | [10.5281/zenodo.21265445](https://doi.org/10.5281/zenodo.21265445) |
| v5 preprint | [10.5281/zenodo.21707501](https://doi.org/10.5281/zenodo.21707501) |
| v4 preprint | [10.5281/zenodo.21444322](https://doi.org/10.5281/zenodo.21444322) |
| v4 code (v4.0), also used by Version 5 | [10.5281/zenodo.21444272](https://doi.org/10.5281/zenodo.21444272) |
| v3 preprint | [10.5281/zenodo.21393420](https://doi.org/10.5281/zenodo.21393420) |
| v3 code (v3.1) | [10.5281/zenodo.21392319](https://doi.org/10.5281/zenodo.21392319) |
| v2 preprint | [10.5281/zenodo.21352530](https://doi.org/10.5281/zenodo.21352530) |
| v2 code | [10.5281/zenodo.21351830](https://doi.org/10.5281/zenodo.21351830) |
| v1 preprint | [10.5281/zenodo.21272959](https://doi.org/10.5281/zenodo.21272959) · carries a notice: its conclusion is wrong |
| v1 code | [10.5281/zenodo.21273211](https://doi.org/10.5281/zenodo.21273211) |

The DOI of v6.0 itself is not listed, because it is created from the release that contains this file. The two all-versions DOIs lead to the latest version.

## Layout

```
followup/    Version 6: pre-registrations, scripts, results (.json), logs, figures
v2/          the model and the statistic, used by Versions 2 to 6
v1/          v1 source, unmodified
results/     run logs for Versions 2 to 5
figures/     figures for Versions 2 to 5
```

The manuscript is on Zenodo and not in this repository.

MIT licence for the code. Manuscript CC-BY-4.0 on Zenodo.
