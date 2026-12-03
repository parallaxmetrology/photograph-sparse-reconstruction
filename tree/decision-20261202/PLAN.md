# Decision round plan (written before any run), 2 Dec 2026

Exploratory development data only. Existing outputs untouched. No messages sent.

## Fixed inputs
Arms D (bounded template-only, ordinary weights) and E (bounded joint, ordinary weights) exactly as in joint-20261202/src/jlib.py (reproduced to 1e-14 against Codex). Outer fire-type exclusion for template, photograph coefficients and kernel; kernel fixed. FSRI budgets 5, 8, 12 (12 primary), Swedish 4, 6, 9. Primary score: RMSE on unmeasured cells, equal-group mean.

## Part 1: net correction q = E - D on unmeasured cells (retrospective, full fields)
Per wall/budget: e = y - D, improvement = sum(2*e*q - q^2) over unmeasured cells; rms(q); oracle fraction f* = e.q / q.q (retrospective only, reported unclipped and clipped to [0,1]; never a parameter).
Classes: negligible if rms(q) < 0.02 (mass-loss points, absolute); wrong direction if f* <= 0; useful direction, excessive amplitude if 0 < f* < 0.5 (full q worsens D); useful direction and amplitude if f* >= 0.5 (full q improves D; f* > 1 means under-amplitude, flagged).
Reproduction target: k=12 HEPT walls f* ~0.375, ~0.371, and a [0,1]-constrained best of 0 for the third.
Measured-location diagnosis: per measured point j, calibration LOO gain of E over D, and e_j*q_j from Part 2, shown for HEPT versus burner, wood crib, gasoline B walls.

## Part 2: one candidate (gamma)
For each measured location j: remove y_j entirely; from the other k-1 values rebuild D and E (bounded coefficients refit on those k-1 values' own LOO predictions); predict location j with both. e_j = y_j - D_{-j}(j), q_j = E_{-j}(j) - D_{-j}(j). y_j is read only afterwards.
gamma = clip(sum e_j q_j / sum q_j^2, 0, 1); gamma = 0 if sum q_j^2 < 1e-12. No grid, no threshold.
Prediction: D_full + gamma*(E_full - D_full), D_full/E_full refit on all k values. Known mismatch: gamma is estimated from k-1-value models at measured points, deployed on k-value models at unmeasured points; reported, not corrected.
Donors: each same-type donor photograph (h from donor features through the evaluated fold's outer-training b) gets its own gamma by the identical procedure. Donor outcomes never used.

## Part 3: decision (k=12, all required)
1. Equal-group mean error of candidate lower than both D and E.
2. Heptane (type mean) candidate-minus-D harm smaller than E-minus-D harm.
3. Candidate beats D on type means of burner, wood crib, gasoline B (magnitude and fraction of E's gain reported).
4. Candidate's equal-group gain over D positive after removing any one fire type.
5. Candidate with correct photograph beats candidate with donor photographs (equal-group mean positive; leave-one-type-out reported).
Magnitudes reported with each; 5% of D error noted as practical reference, not a gate. Swedish reported without retuning as an explicit limit. If any condition fails: freeze, no further search; say whether the next need is independent data, probe placement or a different photographic measurement.

## Checks
(a) Replace unmeasured outcomes with random values: coefficients, gamma, predictions unchanged. (b) For each excluded location j, change y_j to a large value: D_{-j}(j), E_{-j}(j) unchanged; positive control: change another measured value: they change. (c) Outer-group outcomes absent from kernel/template/b (inherited, re-asserted by perturbing the group's outcomes in a copy of mass and re-running outer_ctx).
