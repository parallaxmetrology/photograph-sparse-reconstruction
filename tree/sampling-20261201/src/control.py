"""Run REVISION_PLAN.md addendum R3 once. Reads revision.json (R1 weights). Writes control.json; refuses to overwrite."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent.parent
src = (HERE / "src/run.py").read_text().split("rng = np.random.default_rng(1)")[0]
src = src.replace('OUT = HERE / "result.json"\nif OUT.exists():\n    sys.exit("result exists: scored once")\n', "")
ns = {"__file__": str(HERE / "src/run.py"), "__name__": "x"}
exec(compile(src, "run_defs", "exec"), ns)
globals().update({k: v for k, v in ns.items() if not k.startswith("__")})
OUT = HERE / "control.json"
if OUT.exists(): sys.exit("exists")
base = json.loads((HERE / "result.json").read_text()); rev = json.loads((HERE / "revision.json").read_text())
rng = np.random.default_rng(3); res = {}
for held in FIRES:
    for k in KS:
        lx, ly = base["folds"][held][str(k)]["lx"], base["folds"][held][str(k)]["ly"]
        wt, lam = rev["R1"][held][str(k)]["w"], rev["R1"][held][str(k)]["lam"]
        for w in walls([held]):
            real = dict(S=rmse(w, sel_S(w, k), lx, ly)[0], T=rmse(w, sel_S(w, k) if wt == 0 else sel_T(w, k, wt), lx, ly)[0], C=rmse(w, sel_S(w, k) if lam == 0 else sel_C(w, k, lam), lx, ly)[0])
            orig = {kk: v.copy() for kk, v in feat[w].items()}
            sh = {"T": [], "C": []}
            for _ in range(200):
                p = rng.permutation(55)
                feat[w]["g"] = orig["g"][p]; feat[w]["FS"] = orig["FS"][p]
                sh["T"].append(rmse(w, sel_S(w, k) if wt == 0 else sel_T(w, k, wt), lx, ly)[0])
                sh["C"].append(rmse(w, sel_S(w, k) if lam == 0 else sel_C(w, k, lam), lx, ly)[0])
            feat[w].update(orig)
            res.setdefault(w, {})[k] = dict(real=real, shuf_T=float(np.mean(sh["T"])), shuf_C=float(np.mean(sh["C"])), share_T=float(np.mean(np.array(sh["T"]) <= real["T"] + 1e-12)), share_C=float(np.mean(np.array(sh["C"]) <= real["C"] + 1e-12)))
OUT.write_text(json.dumps(res)); print("written")
