"""Leakage check for the nested FSRI pipeline. Writes ../leak_check_fsri.json."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nested import *   # noqa
H = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(11)
base_mass = load_mass_dict()
base = nested_fsri(base_mass)
def sig(v):   # everything fitted for the fold: parameters, priors, kernels, inner records
    P = v["P"]
    return dict(eps=P["eps"], raw_t=P["raw_t"], rel_t=P["rel_t"], sig={n: P[("sig", n)] for n in ("loo_loc", "sd", "corr")}, prior=list(v["prior_in_train"]) if False else list(map(float, v["prior"])), kern=tuple(v["kern"]),
                inner=[(r["wall"], round(r["flag"], 12), round(r["loc"], 12), round(r["img"], 12), round(r["sd"], 12)) for r in v["inner"]],
                lg=(P["logit"][0], tuple(np.round(P["logit"][1].coef_.ravel(), 10)) if P["logit"][0] == "lr" else P["logit"][1]))
res = {"test_a_all_outcomes_replaced": {}, "test_b_unmeasured_replaced": {}}
# (a) replace ALL outcomes of the outer test group's walls with random values: nothing fitted may change
fails_a = 0
for O in FIRES:
    pm = load_mass_dict()
    for w in walls([O]): pm[w] = rng.normal(pm[w].mean(), 10, 55)
    r = nested_fsri(pm, outers=[O])
    same = []
    for k in KS:
        # kernel/prior in the outer fit use the 6 training groups only; inner records are for training groups only
        a, b = sig(base[(k, O)]), sig(r[(k, O)])
        same.append(a == b)
    res["test_a_all_outcomes_replaced"][O] = all(same); fails_a += (not all(same))
# (b) replace only the unmeasured outcomes of the test walls: flags and decisions must not change, scores must
fails_b = 0; changed_scores = 0; total = 0
for O in FIRES:
    for k in KS:
        pm = load_mass_dict()
        for w in walls([O]):
            un = np.setdiff1d(np.arange(55), SEL[k]); pm[w][un] = rng.normal(pm[w].mean(), 10, len(un))
        r = nested_fsri(pm, ks=[k], outers=[O])
        for a, b in zip(base[(k, O)]["outer"], r[(k, O)]["outer"]):
            total += 1
            ok = a["trust"] == b["trust"] and abs(a["rec"]["flag"] - b["rec"]["flag"]) < 1e-12
            fails_b += (not ok); changed_scores += abs(a["rec"]["loc"] - b["rec"]["loc"]) > 1e-9
res["test_b_unmeasured_replaced"] = dict(walls_budgets=total, decision_or_flag_changed=fails_b, scores_changed=int(changed_scores))
res["passed"] = fails_a == 0 and fails_b == 0 and changed_scores == total

# positive control: the ORIGINAL (leaky) construction fits each training record's prior/kernel excluding only its own type,
# so perturbing the outer test group's outcomes must change the training records. The check has to be able to fail.
def leaky_inner(mass, O, k):
    out = []
    for I in [f for f in FIRES if f != O]:
        groups = [f for f in FIRES if f != I]
        b = fit_prior(mass, groups); lx, ly = fit_kernel(mass, groups, k)
        out += [round(record(w, k, mass, b, lx, ly)["flag"], 12) for w in walls([I])]
    return out
pos = {}
for O in FIRES:
    pm = load_mass_dict()
    for w in walls([O]): pm[w] = rng.normal(pm[w].mean(), 10, 55)
    pos[O] = leaky_inner(base_mass, O, 5) != leaky_inner(pm, O, 5)
res["positive_control_original_construction_changes"] = pos
res["positive_control_detects_leak"] = all(pos.values())
res["passed"] = res["passed"] and res["positive_control_detects_leak"]
(H / "leak_check_fsri.json").write_text(json.dumps(res, default=str, indent=1)); print(json.dumps(res, default=str))
