import sys, pickle
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jlib import *
OUT = Path(__file__).resolve().parent.parent
mass = load_mass_dict()
res = {}
for k in KS:
    for O in FIRES:
        b, lx, ly, T = outer_ctx(mass, O, k)
        ws = walls([O])
        for w in ws:
            y = mass[w]
            r = dict(kern=(lx, ly), b=b)
            r["correct"] = arms(y, SEL[k], lx, ly, T, photo_variant(w, b, "correct"))
            for tag in ("lr", "ud", "rot"):
                r[tag] = arms(y, SEL[k], lx, ly, T, photo_variant(w, b, tag))
            r["swap"] = {d: arms(y, SEL[k], lx, ly, T, photo_variant(w, b, "swap", d)) for d in ws if d != w}
            res[(k, O, w)] = r
pickle.dump(res, open(OUT / "joint_raw.pkl", "wb"))
# quick reproduction print (all-cell RMSE, equal-group mean), matches Codex scoring
for k in KS:
    for sc in ("all", "un"):
        m = {}
        for arm in ("A", "B", "Co", "Do", "Eo", "Dn", "En"):
            g = [np.mean([res[(k, O, w)]["correct"][sc][arm] for w in walls([O])]) for O in FIRES]
            m[arm] = round(float(np.mean(g)), 3)
        print(k, sc, m)
