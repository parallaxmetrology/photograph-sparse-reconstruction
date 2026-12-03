import sys, pickle, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dlib import *
OUT = Path(__file__).resolve().parent.parent
res = pickle.load(open(OUT / "fsri_raw.pkl", "rb")); joint = pickle.load(open(OUT.parent / "joint-20261202/joint_raw.pkl", "rb"))
rows = []
for (k, O, w), r in res.items():
    if k != 12: continue
    j = joint[(k, O, w)]["correct"]; cD = j["coefs"]["Do"]; cE = j["coefs"]["Eo"]
    fit_gain = (j["ecv"] - j["dcv"] @ cD) ** 2 - (j["ecv"] - j["dcv"] @ cE) ** 2     # per-point calibration (in-fit) gain of E over D
    eq = r["correct"]["e"] * r["correct"]["q"]                                      # out-of-fit: e_j*q_j (positive = q points the right way)
    top = int(np.argmax(np.abs(fit_gain)))
    rows.append(dict(wall=w, fire=O, gamma=r["correct"]["gamma"], infit_total=float(fit_gain.sum()), outfit_total=float(eq.sum()),
                     n_points_infit_positive=int((fit_gain > 0).sum()), n_points_outfit_positive=int((eq > 0).sum()),
                     top_point_infit=int(j["sel"][top]), top_point_share=float(fit_gain[top] / fit_gain.sum()) if abs(fit_gain.sum()) > 1e-9 else None,
                     sign_agree=int(((fit_gain > 0) == (eq > 0)).sum()), k=len(eq)))
json.dump(rows, open(OUT / "result_points.json", "w"), indent=1)
for r in rows:
    if r["fire"] in ("HEPT", "BURN", "CRIB", "GASB"): print(r["wall"], {a: (round(v, 3) if isinstance(v, float) else v) for a, v in r.items() if a not in ("wall", "fire")})
