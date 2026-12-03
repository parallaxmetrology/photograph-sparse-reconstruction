"""Run ../REVISION_PLAN.md once. Reads result.json (fold weights, selections). Writes revision.json; refuses to overwrite."""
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
OUT = HERE / "revision.json"
if OUT.exists():
    sys.exit("exists")
base = json.loads((HERE / "result.json").read_text())
rng = np.random.default_rng(2)
rev = {"R1": {}, "R2": {}, "D1": {}, "D2": {}}
W2 = [0, 0.05, 0.1, 0.25]
for held in FIRES:
    train = [w for w in walls(FIRES) if w[:4] != held]; test = walls([held])
    fb = base["folds"][held]; b = fb["b"]
    hcov = {w: feat[w]["f1"] * b[0] + feat[w]["f2"] * b[1] for w in walls(FIRES)}
    for k in KS:
        lx, ly = fb[str(k)]["lx"], fb[str(k)]["ly"]
        bw = min(W2, key=lambda wt: np.mean([rmse(w, sel_S(w, k) if wt == 0 else sel_T(w, k, wt), lx, ly)[0] for w in train]))
        bl = min(W2, key=lambda lam: np.mean([rmse(w, sel_S(w, k) if lam == 0 else sel_C(w, k, lam), lx, ly)[0] for w in train]))
        rev["R1"].setdefault(held, {})[k] = dict(w=bw, lam=bl)
        for w in test:
            y = mass[w]
            sS = sel_S(w, k); sT = sS if bw == 0 else sel_T(w, k, bw); sC = sS if bl == 0 else sel_C(w, k, bl)
            r = dict(S=rmse(w, sS, lx, ly)[0], T=rmse(w, sT, lx, ly)[0], C=rmse(w, sC, lx, ly)[0])
            # R2: kriging of the residual after removing the training-fit image index
            def rimg(sel):
                idx = np.array(sel); res = y[idx] - hcov[w][idx]
                p = recon(idx, res, lx, ly) + hcov[w]; p[idx] = y[idx]
                return float(np.sqrt(np.mean((p - y) ** 2)))
            r2 = dict(S=rimg(sS), C=rimg(sel_C(w, k, base["folds"][held][str(k)]["lam"])))
            rd = [list(rng.choice(55, k, replace=False)) for _ in range(200)]
            r2["R"] = float(np.mean([rimg(s) for s in rd])); r["R_loc"] = float(np.mean([rmse(w, s, lx, ly)[0] for s in rd]))
            r["Cmain_loc"] = base["walls"][w][str(k)]["C"]["rmse"]
            rev["R1"].setdefault(w, {})[k] = r; rev["R2"].setdefault(w, {})[k] = r2
# diagnostics
G = lambda v: np.array([[np.mean([abs(v[i, j] - v[a, c]) for a, c in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)) if 0 <= a < 11 and 0 <= c < 5]) for j in range(5)] for i in range(11)]).ravel()
for w in walls(FIRES):
    y = mass[w]; gm = G(y.reshape(11, 5)); f = feat[w]
    d1 = dict(g=spearmanr(f["g"], gm)[0], gradf1=spearmanr(G(f["f1"].reshape(11, 5)), gm)[0], gradf2=spearmanr(G(f["f2"].reshape(11, 5)), gm)[0],
              f1_mass=spearmanr(f["f1"], y)[0], f2_mass=spearmanr(f["f2"], y)[0])
    rev["D1"][w] = {k: float(v) for k, v in d1.items()}
    k = 8; lx, ly = base["walls"][w][str(k)]["lx_ly"]
    top = gm >= np.percentile(gm, 75)
    pS = recon(np.array(base["walls"][w][str(k)]["S"]["sel"]), y[base["walls"][w][str(k)]["S"]["sel"]], lx, ly)
    se = (pS - y) ** 2
    rk = lambda sel: float(np.mean(rank01(gm)[sel]))
    rev["D2"][w] = dict(share_error_top_quartile=float(se[top].sum() / se.sum()) if se.sum() > 0 else None,
                        rank_S=rk(base["walls"][w]["8"]["S"]["sel"]), rank_T=rk(base["walls"][w]["8"]["T"]["sel"]), rank_C=rk(base["walls"][w]["8"]["C"]["sel"]), rank_oracle=rk(base["walls"][w]["8"]["ORACLE"]["sel"]))
OUT.write_text(json.dumps(rev, default=float))
print("written")
