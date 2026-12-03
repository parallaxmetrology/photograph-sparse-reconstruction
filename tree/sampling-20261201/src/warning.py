"""Run REVISION_PLAN.md addendum R5 once. Writes warning.json; refuses to overwrite."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
HERE = Path(__file__).resolve().parent.parent
src = (HERE / "src/run.py").read_text().split("rng = np.random.default_rng(1)")[0]
src = src.replace('OUT = HERE / "result.json"\nif OUT.exists():\n    sys.exit("result exists: scored once")\n', "")
ns = {"__file__": str(HERE / "src/run.py"), "__name__": "x"}
exec(compile(src, "run_defs", "exec"), ns)
globals().update({k: v for k, v in ns.items() if not k.startswith("__")})
OUT = HERE / "warning.json"
if OUT.exists(): sys.exit("exists")
base = json.loads((HERE / "result.json").read_text()); res = {}
for held in FIRES:
    b = base["folds"][held]["b"]
    for w in walls([held]):
        y = mass[w]; h = feat[w]["f1"] * b[0] + feat[w]["f2"] * b[1]
        for k in KS:
            lx, ly = base["folds"][held][str(k)]["lx"], base["folds"][held][str(k)]["ly"]
            sel = np.array(sel_S(w, k)); l_loc, l_img = [], []
            for j in range(k):
                rest = np.delete(sel, j); t = sel[j]
                p_loc = recon(rest, y[rest], lx, ly)[t]
                p_img = (recon(rest, y[rest] - h[rest], lx, ly) + h)[t]
                l_loc.append((p_loc - y[t]) ** 2); l_img.append((p_img - y[t]) ** 2)
            flag = float(np.sqrt(np.mean(l_img)) - np.sqrt(np.mean(l_loc)))
            pl = recon(sel, y[sel], lx, ly); pi = recon(sel, y[sel] - h[sel], lx, ly) + h; pi[sel] = y[sel]
            el = float(np.sqrt(np.mean((pl - y) ** 2))); ei = float(np.sqrt(np.mean((pi - y) ** 2)))
            res.setdefault(w, {})[k] = dict(flag=flag, loc=el, img=ei)
OUT.write_text(json.dumps(res)); print("written")
