# Verification note: independent reproduction of the same-model diagnostic (2 Dec 2026)

Source: Codex, `Ztoy/output/same-model-independent-20261202/` (REPORT.txt, PLAN.txt, results.json, verification.json, run.py). Codex used its own earlier kriging and bounded-fitting implementation, never my fitting functions.

## Verification
- Diagnostic fractions and magnitudes reproduce to 8.36e-12; original prediction scores match exactly (0.0).
- 525 excluded-value and target-value mutation checks passed: changing the excluded point or the untouched target values cannot change the corresponding subfit predictions.
- My own earlier checks (unmeasured values, excluded value, outer group, positive controls) stand. Frozen bundle: all 70 listed hashes verified unchanged on 2 Dec after this report; the two bundle copies of `dlib.py` and `swedish_gamma.py` differ from the study-tree files only in the relative `sys.path` line, by design. Hashes for the plan, diagnostic spec, layout plan and v14 code and results also verify.

## Central finding, stated precisely (k = 12 measurements, layout A, frozen candidate)
| wall | omitted-point fraction A | same-subfit target fraction B | full-fit target optimum C |
|---|---:|---:|---:|
| HEPT_1 | 1.080 | 0.550 | 0.375 |
| HEPT_3 | 0.779 | 0.417 | 0.371 |

The checks overstate the useful strength of the correction even when the fitted models are held identical. This supports a check-to-target representativeness failure on these walls. It does not establish boundary geometry as the sole cause, a fix that works with permitted measurements, or a general explanation across budgets. For HEPT_1 about 75% and for HEPT_3 about 89% of A - C is the location contrast A - B; these are algebraic shares for those walls, not causal percentages.

Break-even: for a fixed correction with full-field optimum f, a fraction alpha helps only if alpha < 2f. HEPT_1 (f = 0.375) breaks even at 0.750 and its fitted weight is clipped at 1; HEPT_3 (f = 0.371) breaks even at 0.741 and its fitted weight 0.779 just exceeds it. Burner 1 (f = 0.670) tolerates the full correction. Similar overstatement therefore preserves burner gains and still causes heptane harm.

## DIAGNOSTIC ONLY: retrospective counterfactual (not a deployable estimator, not a new candidate)
Applying the target-informed subfit fraction B, clipped to [0,1], to the frozen full fit uses hidden outcomes:
| wall | template RMSE | frozen candidate | counterfactual with B |
|---|---:|---:|---:|
| HEPT_1 | 1.997 | 2.236 | 1.882 |
| HEPT_3 | 2.361 | 2.389 | 2.224 |
| BURN_1 | 1.560 | 1.069 | 0.948 |
| GASB_1 | 2.301 | 2.301 | 2.194 |
The discrepancy is large enough to turn useful photographic information into harmful overcorrection. It does not solve how to choose the weight from permitted measurements, and no feature, threshold or rule is chosen from it.

## Caveats preserved
- Pooling weights: B weights each subfit implicitly by its correction energy on the targets, which differs from the check weights. Reweighting the subfit target-optimal fractions by check energy gives 0.614 (HEPT_1) and 0.402 (HEPT_3), still well below A: the discrepancy is not just a pooling-weight switch, and it is a representativeness failure that includes location-dependent errors and influence.
- Unresolved: at 8 the median A - B is near zero with mixed cases; at 5 only 7 walls qualify; heptane 2 (components oppose each other, percentages misleading) and gasoline B 1 (large model-change component and sign discrepancy) remain unexplained; 9 of 21 walls fall below the 0.02 guard at 12, so the cohort (12 walls, 5 fire types) is restricted.
- Small-correction instability: wood crib 1 has full-fit rms 0.0228 and C about 21; group means of fractions are not robust evidence.
- Layout P lowered the support mismatch and worsened actual reconstruction (24% on the common set); a mechanism diagnosis does not imply a practical intervention.
