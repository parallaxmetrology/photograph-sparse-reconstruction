import json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent.parent
src = (H / "src/sampling_eval.py").read_text().split("res = {\"slabs\"")[0].replace('OUT = H / "result_sampling.json"\nif OUT.exists(): sys.exit("result exists: scored once")\n', "")
ns = {"__file__": str(H / "src/sampling_eval.py"), "__name__": "x"}; exec(compile(src, "defs", "exec"), ns); globals().update({k: v for k, v in ns.items() if not k.startswith("__")})
OUT = H / "result_development.json"
if OUT.exists(): sys.exit("exists")
SL = list(grids); FEAT = {n: features(n, reg[n]["corners"]) for n in reg}
def recon_prior(idx, y, h):
    p = recon(idx, y[idx] - h[idx]) + h; p[idx] = y[idx]; return p
res = {}
for held in "ABCDH":
    train = [s for s in SL if MIX[s] != held]; test = [s for s in SL if MIX[s] == held]
    Xg = np.concatenate([CENTRALITY - CENTRALITY.mean() for s in train]); Yg = np.concatenate([grids[s].ravel() - grids[s].mean() for s in train])
    bc = float(np.linalg.lstsq(Xg[:, None], Yg, rcond=None)[0][0])
    tr_img = [s for s in train if s in FEAT]
    Xi = np.vstack([FEAT[s][:, :2] for s in tr_img]); Yi = np.concatenate([grids[s].ravel() - grids[s].mean() for s in tr_img])
    bi = np.linalg.lstsq(Xi, Yi, rcond=None)[0]
    Xb = np.vstack([np.c_[CENTRALITY - CENTRALITY.mean(), FEAT[s][:, :2]] for s in tr_img]); bb = np.linalg.lstsq(Xb, Yi, rcond=None)[0]
    res[held] = {"b_c": bc, "b_img": bi.tolist(), "b_both": bb.tolist(), "slabs": {}}
    for s in test:
        y = grids[s].ravel(); cc = CENTRALITY - CENTRALITY.mean(); r = {}
        for k in KS:
            idx = pick(k); row = {"loc": score(y, idx)["rmse"]}
            p = recon_prior(idx, y, bc * cc); row["geom"] = float(np.sqrt(np.mean((p - y) ** 2)))
            if s in FEAT:
                p = recon_prior(idx, y, FEAT[s][:, :2] @ bi); row["img"] = float(np.sqrt(np.mean((p - y) ** 2)))
                p = recon_prior(idx, y, np.c_[cc, FEAT[s][:, :2]] @ bb); row["both"] = float(np.sqrt(np.mean((p - y) ** 2)))
            r[k] = row
        res[held]["slabs"][s] = r
OUT.write_text(json.dumps(res)); print("written")
