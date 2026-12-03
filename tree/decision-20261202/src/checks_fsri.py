import sys, json, copy
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dlib import *
OUT = Path(__file__).resolve().parent.parent
mass = load_mass_dict(); rng = np.random.default_rng(7); R = {}
cases = [(12, "HEPT"), (12, "BURN"), (8, "CRIB"), (5, "GASB")]
# (a) unmeasured outcomes replaced
a = 0.0; ps = 0.0; n = 0
for k, O in cases:
    sel = SEL[k]; un = np.setdiff1d(np.arange(55), sel); b, lx, ly, T = outer_ctx(mass, O, k)
    for w in walls([O]):
        h = photo_variant(w, b, "correct"); y = mass[w].copy(); y2 = y.copy(); y2[un] = rng.normal(0, 50, len(un))
        r1 = gamma_candidate(y, sel, lx, ly, T, h); r2 = gamma_candidate(y2, sel, lx, ly, T, h)
        a = max(a, abs(r1["gamma"] - r2["gamma"]), np.abs(r1["pred"] - r2["pred"]).max(), np.abs(r1["coefs"]["Eo"] - r2["coefs"]["Eo"]).max()); n += 1
        # scores change
        ps = max(ps, abs(np.sqrt(np.mean((r1["pred"] - y)[un] ** 2)) - np.sqrt(np.mean((r1["pred"] - y2)[un] ** 2))))
R["a_unmeasured_replaced"] = dict(max_abs_change_gamma_pred_coef=float(a), score_change_max=float(ps), n=n)
# (b) excluded value absent from every fit predicting it; positive control
b_same = 0.0; b_ctrl = 1e9; n = 0
for k, O in cases:
    sel = SEL[k]; b, lx, ly, T = outer_ctx(mass, O, k)
    for w in walls([O]):
        h = photo_variant(w, b, "correct"); y = mass[w]
        for j, t in enumerate(sel):
            rest = np.delete(sel, j); y2 = y.copy(); y2[t] += 1000.0
            r1 = arms(y, rest, lx, ly, T, h); r2 = arms(y2, rest, lx, ly, T, h)
            b_same = max(b_same, abs(r1["preds"]["Do"][t] - r2["preds"]["Do"][t]), abs(r1["preds"]["Eo"][t] - r2["preds"]["Eo"][t]))
            o = rest[0]; y3 = y.copy(); y3[o] += 5.0; r3 = arms(y3, rest, lx, ly, T, h)
            b_ctrl = min(b_ctrl, abs(r3["preds"]["Eo"][t] - r1["preds"]["Eo"][t]) + abs(r3["preds"]["Do"][t] - r1["preds"]["Do"][t]))
        n += 1
R["b_excluded_value"] = dict(max_change_when_excluded_value_altered=float(b_same), min_change_in_positive_control=float(b_ctrl), n_walls=n)
# (c) outer group outcomes absent from kernel/template/b
c = 0.0
for k, O in cases:
    m2 = {w: v.copy() for w, v in mass.items()}
    for w in walls([O]): m2[w] = m2[w] + rng.normal(0, 30, 55)
    b1, lx1, ly1, T1 = outer_ctx(mass, O, k); b2, lx2, ly2, T2 = outer_ctx(m2, O, k)
    c = max(c, np.abs(np.asarray(b1) - np.asarray(b2)).max(), abs(lx1 - lx2), abs(ly1 - ly2), np.abs(T1 - T2).max())
R["c_outer_group_perturbed"] = dict(max_change_b_kernel_template=float(c))
json.dump(R, open(OUT / "checks_fsri.json", "w"), indent=1); print(json.dumps(R, indent=1))
