# Third pre-registration: rate-matched controls for the E-to-I knockout

Status: FROZEN 2026-12-13 by Larry, before any run on seeds 390-394 or 400-404.
Code: `followup_runs.py`, jobs `cal3`, `run3` and `analyze3`.
Earlier files: `PREREG_knockout_C9_2026-12-11.md`, `PREREG2_shift_2026-12-12.md`. Anything not restated here follows PREREG2.

Motivation and Disclosure
Under PREREG2 (seeds 300-304) the E-to-I knockout was classed "gone" and the I-to-I knockout "survives". The E-to-I knockout also moves the operating point: pyramidal rate from 3.2-8.5 Hz to 19-31 Hz, interneuron rate from 7-55 Hz to 2.6-8 Hz. The interneuron constant current (120 pA) is subthreshold by design, so interneurons fire mainly when recruited by pyramidal cells. The loss of synchrony could therefore come from the loop being cut or from interneurons receiving too little input. The rules below were written after the PREREG2 results had been inspected. The registered runs use seeds that have not been used: 400-404, with 390-394 for calibration only.

Common Settings
320+80 network, LIF interneurons, tau_GABA in {2, 3, 4, 6, 8, 12, 16, 24} ms, band 20-90 Hz, jitter width 25 ms, jitter null and shift null with N_surr = 2000 each, band-edge screen only. Tier 1 (presence), the definition of R, the margin, the paired drop, the four classes and the majority rule are those of PREREG2, computed on seeds 400-404.

Conditions (seeds 400-404)
1. intact.
2. ei: E-to-I weight set to zero.
3. ei+poisson (primary control): E-to-I weight set to zero. Each interneuron receives 64 independent Poisson inputs (64 = 320 x 0.20, the mean E-to-I in-degree). Each input has rate r(tau) and adds the intact E-to-I weight to the excitatory conductance. r(tau) is the median pyramidal rate at that tau over seeds 300-304 in `pr2_none.json`. The rate is constant in time. This matches the mean and the variance of the removed input and removes its timing.
4. ei+current (secondary control): E-to-I weight set to zero. The interneuron constant current is raised from 120 pA to I*(tau), found by the calibration below.

Calibration of I*(tau) (seeds 390-394, simulation only, no surrogates)
Target: rate_I_intact(tau), the median interneuron rate at that tau over seeds 300-304 in `pr2_none.json`. For a candidate current, rate_I_cal is the median interneuron rate over seeds 390-394 in the ei network. Bisection on the current between 120 pA and 480 pA, at most 12 steps, stopping when abs(rate_I_cal - rate_I_intact) / rate_I_intact <= 0.10. If the target is not reached within 12 steps or lies outside the bracket, that tau is "not calibrated" and is left out of the secondary control. I*(tau) is fixed before any run on seeds 400-404.

Manipulation Checks (reported, not part of any verdict)
For each condition and tau: pyramidal rate and interneuron rate, next to the intact values.

Verdicts
For conditions 2, 3 and 4, each tau in R is classed against the intact network (survives, weakened, gone, inconclusive) and the sweep verdict is the majority class, "mixed" if none exceeds 50%, as in PREREG2. |R| >= 3 is required.

Replication gate: the controls are interpreted only if condition 2 (ei) is again "gone" or "weakened" on seeds 400-404. If it is "survives", PREREG2's verdict did not replicate; this is reported and no control is interpreted.

Interpretation (the primary control decides)
- ei+poisson gone: restoring the mean and variance of the interneurons' excitatory input does not bring synchrony back. The loss of synchrony in the knockout is attributed to the loop being cut. The PING attribution stands with respect to this confound.
- ei+poisson survives: synchrony returns without the E-to-I loop. The "gone" verdict in the knockout is attributed to the operating point, and the PING attribution from the knockout is withdrawn.
- ei+poisson weakened: the timing of E-to-I input contributes to synchrony but is not shown to be necessary. No PING attribution from the knockout.
- mixed or inconclusive: no conclusion.
The secondary control (ei+current) is reported with the same classes. If it disagrees with the primary control, the primary decides and the disagreement is reported.

Stated Limits of the Controls
The Poisson input is not theta-modulated, whereas the E-to-I input it replaces is. Every interneuron receives the same number of inputs, whereas in-degree varies across cells in the intact network. Neither control fixes the pyramidal rate.

Exploratory (descriptive only, no verdict)
The I-to-I knockout is run on seeds 400-404 and the statistic is additionally computed in a 10-90 Hz band, to see whether its peak lies below 20 Hz at large tau. The shift null is also computed for the interneuron population (N_surr = 200), as in PREREG2.

Implementation Notes
The Poisson input is a Brian2 PoissonInput on the interneurons' excitatory conductance (N = 64, rate r(tau), weight = the intact scaled E-to-I weight). The constant current is changed by setting ca1_v2.I_DRIVE_INT_LIF for the run; the archived file is not edited. For the secondary control, a tau that was not calibrated is not run and counts as p = 1 in the Holm correction, so the family size stays 8. The shift-null generator is seeded with 100000000 * (condition index + 1) + 10000 * tau + seed. The exploratory 10-90 Hz statistic for the I-to-I knockout uses 200 surrogates per null.
