import sys, pickle, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dlib import *
OUT = Path(__file__).resolve().parent.parent
mass = load_mass_dict(); res = pickle.load(open(OUT / "fsri_raw.pkl", "rb"))
joint = pickle.load(open(OUT.parent / "joint-20261202/joint_raw.pkl", "rb"))
R = {"part1": [], "cand": {}}
rm = lambda a: float(np.sqrt(np.mean(a ** 2)))
# consistency with joint_raw
mx = 0
for key, r in res.items():
    k, O, w = key; mx = max(mx, np.abs(r["correct"]["D"] - joint[key]["correct"]["preds"]["Do"]).max(), np.abs(r["correct"]["E"] - joint[key]["correct"]["preds"]["Eo"]).max())
R["max_diff_vs_joint"] = float(mx)
# Part 1
for (k, O, w), r in res.items():
    y = mass[w]; un = np.setdiff1d(np.arange(55), SEL[k]); c = r["correct"]
    q = (c["E"] - c["D"])[un]; e = (y - c["D"])[un]
    imp = float(np.sum(2 * e * q - q * q)); qq = float(q @ q); f = float(e @ q / qq) if qq > 1e-12 else None
    cl = 0.0 if f is None else float(np.clip(f, 0, 1))
    qr = rm(q)
    cls = "negligible" if qr < 0.02 else ("wrong direction" if f <= 0 else ("useful direction, excessive amplitude" if f < 0.5 else "useful direction and amplitude"))
    R["part1"].append(dict(k=k, fire=O, wall=w, rms_q=qr, rms_e=rm(e), improvement_sumsq=imp, f_star=f, f_clipped=cl, cls=cls, fE=rm(e - q), fD=rm(e), fC=rm(e - c["gamma"] * q) if False else rm(y[un] - c["pred"][un]), gamma=c["gamma"]))
json.dump(R, open(OUT / "result_part1.json", "w"), indent=1)
for r in R["part1"]:
    if r["k"] == 12 and r["fire"] in ("HEPT", "BURN", "CRIB", "GASB"): print(r["fire"], r["wall"], {a: (round(v, 3) if isinstance(v, float) else v) for a, v in r.items() if a in ("rms_q", "f_star", "improvement_sumsq", "cls", "gamma", "fD", "fE", "fC")})
