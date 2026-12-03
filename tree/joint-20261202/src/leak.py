import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jlib import *
OUT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(20261202)
m0 = load_mass_dict()
rep = {"unmeasured_replaced": {"max_coef_change": 0, "max_pred_change": 0, "max_score_change": 0, "kernel_prior_template_change": 0},
       "measured_replaced_positive_control": {"max_coef_change": 0, "max_pred_change": 0}}
for k in KS:
    for O in FIRES:
        ws = walls([O]); un = np.setdiff1d(np.arange(55), SEL[k]); sel = np.array(SEL[k])
        m1 = load_mass_dict(); m2 = load_mass_dict()
        for w in ws:
            m1[w] = m1[w].copy(); m1[w][un] = rng.normal(10, 5, len(un))      # unmeasured outer-test outcomes replaced
            m2[w] = m2[w].copy(); m2[w][sel] = m2[w][sel] + rng.normal(0, 3, len(sel))  # measured replaced
        c0 = outer_ctx(m0, O, k); c1 = outer_ctx(m1, O, k)
        rep["unmeasured_replaced"]["kernel_prior_template_change"] = max(rep["unmeasured_replaced"]["kernel_prior_template_change"],
            float(np.max(np.abs(c0[0] - c1[0]))) + abs(c0[1] - c1[1]) + abs(c0[2] - c1[2]) + float(np.max(np.abs(c0[3] - c1[3]))))
        for w in ws:
            h = photo_variant(w, c0[0], "correct")
            a0 = arms(m0[w], SEL[k], *c0[1:3], c0[3], h); a1 = arms(m1[w], SEL[k], *c1[1:3], c1[3], h); a2 = arms(m2[w], SEL[k], *c0[1:3], c0[3], h)
            for n in a0["coefs"]:
                rep["unmeasured_replaced"]["max_coef_change"] = max(rep["unmeasured_replaced"]["max_coef_change"], float(np.max(np.abs(a0["coefs"][n] - a1["coefs"][n]))))
                rep["unmeasured_replaced"]["max_pred_change"] = max(rep["unmeasured_replaced"]["max_pred_change"], float(np.max(np.abs(a0["preds"][n] - a1["preds"][n]))))
                rep["unmeasured_replaced"]["max_score_change"] = max(rep["unmeasured_replaced"]["max_score_change"], abs(a0["un"][n] - a1["un"][n]))
                rep["measured_replaced_positive_control"]["max_coef_change"] = max(rep["measured_replaced_positive_control"]["max_coef_change"], float(np.max(np.abs(a0["coefs"][n] - a2["coefs"][n]))))
                rep["measured_replaced_positive_control"]["max_pred_change"] = max(rep["measured_replaced_positive_control"]["max_pred_change"], float(np.max(np.abs(a0["preds"][n] - a2["preds"][n]))))
        # selected locations are coordinate-only
print(json.dumps(rep, indent=1)); json.dump(rep, open(OUT / "leak_check.json", "w"), indent=1)
