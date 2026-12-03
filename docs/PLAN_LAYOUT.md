# Equal-budget layout comparison: rules and metrics (written before any layout outcome was scored), 2 Dec 2026

Rehearsal on FSRI development data only. It cannot confirm anything and nothing from it may change D, E or C. Coordinates-only diagnostics may be inspected first; outcomes are scored once afterwards.

## Layouts (deterministic; ties to the lowest cell index; budget k = 5, 8, 12)
Grid: 11 x 5 cells (88-in. by 40-in., 8-in. pitch). Rim = first or last row or column. Interior = all other cells.
- Layout A (frozen, existing): farthest-point from the cell nearest the grid centroid.
- Layout B (boundary retained, interior checks): k_b = ceil(k/2) rim cells by farthest-point among rim cells, starting at rim cell index 0; then k_i = k - k_b interior cells, each chosen as the interior cell whose nearest chosen cell (rim or interior) is farthest.
Kernel selection for a layout uses that layout's cells on the training groups (same procedure as before); template, photograph coefficients and gamma procedure unchanged.

## Scoring sets
Common set S_c = cells measured under neither layout at the same k (primary between-layout comparison). Operational: each layout's own unmeasured cells (reported). Dense map cells are ground truth for scoring only; they never enter fitting or placement.

## Support diagnostics (coordinates only)
For the omitted-point checks (each measured cell vs the other k-1) and for the scoring cells (vs the k measured): nearest-measurement distance (mean, 90th percentile, in inches), fraction outside the convex hull of the support. Mismatch metric M = absolute difference of the two means / mean scoring distance. Computed per layout and budget.

## Outcomes
1. Equal-group RMSE of D, E, C on S_c and on own unmeasured sets, per layout.
2. Benefit E over D and C over D, and increment of C over E (E error minus C error), on S_c; B minus A.
3. Agreement between gamma and the retrospective clipped optimal fraction f* on S_c (walls with rms q >= 0.02): mean absolute difference (MAE) and Spearman across walls. f* is a diagnostic, never a parameter.

## Evidence rules
Supports the mismatch explanation only if ALL hold at k = 12: (i) M lower under B than A; (ii) gamma-to-f* MAE lower under B by at least 20%; (iii) the C-over-E increment on S_c changes in the direction of larger benefit under B at a majority of fire types, rather than D, E and C improving together by about the same amount (the difference between B-minus-A change in E error and in C error is at least 0.01 and has the sign favouring C).
Weakens it if M falls but MAE does not, or if all three estimators improve together (condition iii fails), or if M does not fall.
Neither: any other pattern. Single-layout improvement alone does not support the mechanism. Results at 5 and 8 reported without separate claims.

## Amendment 1 (before any layout outcome was scored; made after viewing coordinate diagnostics, layout_coordinates.json)
Coordinates showed that layout B, as specified, does not lower the check-versus-scoring distance mismatch (k=12: M 0.91 for A, 0.88 for B; k=8: 1.03 vs 1.35), because omitting any measurement from a sparse design always opens a gap. B stays as the specified boundary/interior comparison. A third layout P is added as the lever on mismatch itself, rule fixed here: m = ceil(k/2) sites by layout A's rule; each remaining measurement is placed at an unchosen cell one pitch (8 in.) from a site, cycling sites in order, choosing the neighbour farthest from all other chosen cells, ties to lowest index (src/layouts.py layout_P). Coordinates give M = 0.09, 0.43, 0.25 for k = 5, 8, 12, at the cost of wider coverage gaps. Evidence rule (i)-(iii) applies to B and to P separately, each against A; the common scoring set is the cells measured under none of A, B, P. A reduction of M under P that is not followed by better gamma agreement or a larger C-over-E increment weakens the explanation.
