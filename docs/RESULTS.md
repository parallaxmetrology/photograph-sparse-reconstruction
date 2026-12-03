# Decision round results, 2 Dec 2026

Exploratory development data (FSRI 21 walls; Swedish 8 slabs). Plan in `PLAN.md` (hash in `FREEZE_plan.sha256`) was written before any run. No messages sent, nothing committed. Scores: RMSE on unmeasured cells, equal-group means, mass-loss points (Swedish mm). D = calibrated template-only, E = bounded joint, C = the one candidate D + gamma (E - D).

## 1. Corrected interpretations
- At 12 measurements same-type donors keep 38% of E's gain over D (ratio 0.383; the 39% quoted earlier is a one-point rounding difference) (D 1.484, donor 1.442, correct 1.376). "Most of the photograph's value is shared exposure-type structure" holds at 5 (84% kept) and is mixed at 8 (55%), not at 12.
- My proposed test (correct beats donor by more than donor beats template) is met at 12: 0.067 versus 0.042. It is positive exploratory evidence of wall-specific predictive information, not independent validation. It coexists with E - D nearly vanishing without burner (0.17%); the two are different questions.
- A fitted photographic coefficient is not a confidence score; its correlation with realised gain cannot show whether measurements can identify useful corrections. The earlier statement is withdrawn as evidence on that question.
- "Removing a row from the calibration regression" was regression-row sensitivity, not physically removing a measurement and rebuilding the models (the gamma procedure below does the latter).
- ||type-mean correction||^2 / ||own correction||^2 is not explained variance, can exceed one, and is not an additive partition. Withdrawn.
- The orthogonalised revision changed the feasible family and fitting procedure; its failure rejects that revision, not the collinearity explanation.

## 2. Net correction q = E - D (full fields, retrospective only)
Improvement over the 55-k unmeasured cells = sum(2 e q - q^2), e = y - D. Classes (declared in the plan): negligible (rms q < 0.02), wrong direction (f* <= 0), useful direction with excessive amplitude (0 < f* < 0.5), useful direction and amplitude (f* >= 0.5). f* = e.q/q.q is never a parameter.

Counts of 21 walls: k=5: 14 negligible, 3 useful, 2 excessive, 2 wrong. k=8: 5 / 8 / 5 / 3. k=12: 9 / 8 / 3 / 1.

k=12 reproduction: HEPT_1 f* = 0.375 (rms q 2.01, improvement -43.4); HEPT_3 f* = 0.371 (rms q 2.15, -51.4); HEPT_2 f* = -1.28, so the [0,1] best is 0 (rms q only 0.20, -5.9). Useful comparators: burner walls f* 0.67 / 1.05 / 0.77 (rms q 1.7-2.1, improvements +56 to +135); gasoline B_2 f* 0.57 (rms q 1.88, +20); wood crib_2 f* 0.66 (rms q 1.11, +16), wood crib_3 f* 0.44 (excessive, -8.8). Large f* with tiny q (wood crib_1 f* 21, rms q 0.02; gasoline B_1 f* 2.9, rms q 0.49) are not interpreted.

Measured-location diagnosis (k=12): HEPT_1 and HEPT_3 look as good as burner walls at the measured points. Summed calibration gain of E over D at the 12 measured points is +221 (HEPT_1) and +191 (HEPT_3), against +307 to +691 on burner; the out-of-fit e_j q_j sums are +222 and +164, with q helping at 10 and 9 of the 12 points. The measured points therefore do not contradict q on heptane; they support it. The unmeasured cells say the amplitude is too large (f* about 0.37). In HEPT_3 one point (index 49) carries 69% of the in-fit gain; wood crib_2/3 show similar concentration (60-65%), so concentration does not separate harmful from useful cases here. The discrepancy sits between where the probes were placed and where the error is, which the probes cannot see.

## 3. Candidate (gamma)
Procedure exactly as in PLAN.md (k-1 rebuild with its own LOO calibration, e_j and q_j stored after both predictions fixed, gamma clipped to [0,1], zero if sum q^2 < 1e-12, no search). Known mismatch: gamma comes from k-1-value models predicting measured points; it is applied to k-value models over unmeasured cells.

k=12 (equal-group, unmeasured): D 1.4840, E 1.3755, C 1.3682. C is 7.8% below D and 0.5% below E. Walls harmed relative to D: C 2, E 4 (of 21). Gamma: 12 walls 0, 5 walls 1, 4 walls in between.
By type, gain over D (E / C): burner 0.745 / 0.745; wood crib 0.036 / 0.093; gasoline B 0.140 / 0.054; heptane -0.174 / -0.089; gasoline A 0.013 / 0.006; foam crib and upholstered chair 0.
Wall-level story on heptane: HEPT_3 harm cut from +0.24 to +0.03 (gamma 0.78); HEPT_2 harm removed (gamma 0); HEPT_1 not repaired (gamma 1, harm +0.24). Gasoline B_1 lost its useful E gain (gamma 0: 2.30 vs E 2.04).
k=8: D 1.8915, E 1.7788, C 1.6628 (C 12.1% below D). Gain concentrated in burner; leave-burner-out increment over D is -0.014. k=5: D 2.860, E 2.700, C 2.662; nearly all of the gain sits on wood crib (1.334 of about 1.38 summed over types), with 15 of 21 walls at gamma 0.

## 4. Decision conditions at k=12
1. Lower than D and E: PASS (1.368 vs 1.484 and 1.376; margin over E 0.007).
2. Heptane harm decreases: PASS (+0.174 to +0.089; still harm).
3. Useful increments on burner, wood crib, gasoline B: PASS in sign (burner full 0.745; wood crib 0.093, above E; gasoline B 0.054, 38.6% of E's 0.140).
4. Positive after removing any one type: PASS; minimum is without burner, +0.011 (0.8% of D); other removals +0.119 to +0.150.
5. Correct beats same-type donors under identical gamma fitting: PASS; equal-group donor - correct = 0.052 (donor C 1.4206); leave-one-type-out 0.038 to 0.062.

All five conditions are met, with small margins on conditions 1, 3 (gasoline B) and 4. Practical size: 7.8% of D overall, 0.8% without burner. Gamma's own contribution beyond E is 0.5%, built on repairing two of three heptane walls, one lost useful correction, and twelve walls at gamma 0. Conditions were chosen after the D and E results on the same walls: this licenses an independent test, not a performance claim. At k=8 condition 4 fails (-0.014 without burner) and at k=5 the gain is one type, so nothing here supports a budget-general claim.

Swedish (no retuning), D / E / C: k=4 11.404 / 12.796 / 12.786; k=6 10.444 / 10.940 / 10.608; k=9 11.260 / 11.814 / 11.682. Slabs harmed relative to D (C / E, of 8): 2/3, 1/3, 3/3. Gamma shrinks the harm at 6 and 9 without removing it; the candidate does not make image addition safe on these slabs. Material-independent reliability is not claimed.

## 5. Checks (checks_fsri.json)
- Unmeasured outcomes replaced by random values: gamma, predictions, coefficients change by 0.0; scores change (up to 55.9), as they should.
- Altering the excluded y_j by 1000 changes D_-j(j) and E_-j(j) by 0.0; altering another measured value changes them (minimum change 0.24).
- Perturbing the outer group's outcomes leaves prior coefficients, kernel and template unchanged (0.0).
- joint_raw and this round's D/E agree to 0.0.

## 6. Judgment: ADVANCE for independent testing (formal conditions met), not as a result
A. Does correct pairing contain useful predictive information? Yes at 12 measurements, exploratory (correct beats donor under E and under C, after removing any type). Weaker at 5 and 8.
B. Does it improve the calibrated generic pattern? Yes at 12, modestly (7.3% for E, 7.8% for C), dependent on burner (0.17% / 0.8% without it) and harmful on heptane and on every Swedish budget.
C. Can the permitted sparse measurements determine how much to use? Only weakly. Gamma fixed two of three heptane walls and sacrificed one useful correction; the measured points supported q on the unrepaired HEPT_1, so no rule built from these probe locations could separate it. The limiting factor is where the probes sit relative to the unmeasured error, not the choice of weight.

## 7. Next independent experiment
Matched dataset with several surfaces per exposure and photographs whose relation to damage differs between repeats; freeze D, E and C (this gamma, no retuning) and the 12-measurement budget; preregister scoring on unmeasured cells with D as comparator and same-type donor swaps; add probe placement as a factor (the current farthest-point design versus placements that include cells chosen without outcome information but spread across the photographic correction q, which is computable before any physical value); a different photographic measurement is the second priority if heptane-like cases persist. If C does not beat D by at least 5% without its most favourable type, the claim narrows to burner-like exposures.

## Corrections added 2 Dec (later), see ../protocol-v4-20261202/CORRECTIONS_v4.md
Section 6 C said no rule built from these probe locations could separate HEPT_1: withdrawn (the tested procedure did not; impossibility not shown). Section 7's placement informed by q is withdrawn: q depends on measured values and fitted coefficients and is not computable before measuring. Sampling mismatch is a hypothesis, not an isolated cause. The layout rehearsal is in PLAN_LAYOUT.md and result_layouts.json.
