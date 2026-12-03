"""Run REVISION_PLAN.md addendum R4 once. Writes within.json; refuses to overwrite."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent.parent
src = (HERE / "src/run.py").read_text().split("rng = np.random.default_rng(1)")[0]
src = src.replace('OUT = HERE / "result.json"\nif OUT.exists():\n    sys.exit("result exists: scored once")\n', "")
ns = {"__file__": str(HERE / "src/run.py"), "__name__": "x"}
exec(compile(src, "run_defs", "exec"), ns)
globals().update({k: v for k, v in ns.items() if not k.startswith("__")})
OUT = HERE / "within.json"
if OUT.exists(): sys.exit("exists")
base = json.loads((HERE / "result.json").read_text()); rng = np.random.default_rng(4); res = {}
for w in walls(FIRES):
    fire = w[:4]; others = [v for v in walls([fire]) if v != w]
    A = np.vstack([np.c_[feat[v]["f1"], feat[v]["f2"]] for v in others]); B = np.concatenate([mass[v] - mass[v].mean() for v in others])
    b = np.linalg.lstsq(A, B, rcond=None)[0]; h = feat[w]["f1"] * b[0] + feat[w]["f2"] * b[1]
    y = mass[w]
    for k in KS:
        lx, ly = base["folds"][fire][str(k)]["lx"], base["folds"][fire][str(k)]["ly"]
        def rimg(sel):
            idx = np.array(sel); p = recon(idx, y[idx] - h[idx], lx, ly) + h; p[idx] = y[idx]
            return float(np.sqrt(np.mean((p - y) ** 2)))
        sS = sel_S(w, k); rd = [list(rng.choice(55, k, replace=False)) for _ in range(200)]
        res.setdefault(w, {})[k] = dict(S_loc=rmse(w, sS, lx, ly)[0], S_img=rimg(sS), R_loc=float(np.mean([rmse(w, s, lx, ly)[0] for s in rd])), R_img=float(np.mean([rimg(s) for s in rd])),
                                         b=b.tolist())
OUT.write_text(json.dumps(res)); print("written")
