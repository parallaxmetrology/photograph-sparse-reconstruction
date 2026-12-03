# Same-model diagnostic: specification (written before it was computed), 2 Dec 2026

Retrospective diagnostic on already exposed FSRI development data. D, E, C, their training exclusions, features, bounds, kernel and selection rules are unchanged (`src/dlib.py`, `src/jlib.py`). No new estimator, threshold or layout; nothing here tunes or rescues the candidate. Layout A (frozen farthest-point) only; budgets 5, 8, 12 (12 primary). Correct photograph only.

## Subfits
For each measured cell j in S (|S| = k): remove y_j; fit D_-j and E_-j from the other k-1 values by the existing procedure (coefficients from their own leave-one-out predictions); fix these models, priors, kernel and predictions. The identical pair is evaluated at j and across the target set U = cells measured under the full set S's complement (A's own unmeasured cells, 55-k; none of them enters any subfit or the full fit). Define on any cell x: q_-j(x) = E_-j(x) - D_-j(x), e_-j(x) = y(x) - D_-j(x). Target outcomes are read only after all predictions are fixed.
Full fit: D, E from all k values; q(x) = E(x) - D(x), e(x) = y(x) - D(x).

## Quantities (unclipped for the decomposition)
- A = sum_j e_-j(j) q_-j(j) / sum_j q_-j(j)^2 (omitted-point fraction; the numerator and denominator of gamma before clipping).
- B = sum_j sum_{x in U} e_-j(x) q_-j(x) / sum_j sum_{x in U} q_-j(x)^2 (pooled target-optimal fraction of the same k subfits; every (j, x) pair has equal weight, equal weight per subfit because |U| is common).
- C = sum_{x in U} e(x) q(x) / sum_{x in U} q(x)^2 (target-optimal fraction of the full-k fit).
- Decomposition: A - C = (A - B) + (B - C). A - B changes the evaluation locations (omitted point versus targets) with the subfit ensemble held fixed; B - C compares the ensemble with the full fit on the same targets. Retrospective; not a proof of a sole cause.
- Correction magnitudes: rms of q_-j(j) over j (check magnitude), rms of q_-j(x) pooled over j and U (subfit target magnitude), rms of q(x) over U (full magnitude).
- Clipped versions (to [0,1]) reported only as interpretation.

## Guards, cohorts, aggregation
A fraction is undefined when its denominator corresponds to an rms correction below 0.02 mass-loss percentage points (FSRI endpoint; for any new endpoint the cutoff is declared as a fraction of the endpoint's D error scale before outcomes are opened, not carried over). The matched cohort for every comparison is the walls with all three of A, B, C defined; exclusions are listed. Summaries: wall-level, then mean within exposure group (fire type) over matched walls, then equal-group mean over groups with at least one matched wall; medians reported beside means. HEPT 1-3, BURN 1-3, CRIB 1-3 and GASB 1-3 reported individually.

## Boundary / support-removal diagnosis
Each omitted j is classed outside-hull when cell j lies outside the convex hull of the other k-1 measured cells (tolerance 1e-9), else inside. Report, over matched walls, the share of sum e q and of sum q^2 at checks contributed by outside-hull checks, and A and B restricted to the outside-hull and inside-hull subfits separately (same matched cohort, where defined). These are descriptive classes, not a rule.

## Reading rules (no pass threshold)
Describe what share of A - C sits in A - B and in B - C by the equal-group mean and wall counts; whether disagreement concentrates at outside-hull checks; magnitudes. State what is explained and what is unresolved.
