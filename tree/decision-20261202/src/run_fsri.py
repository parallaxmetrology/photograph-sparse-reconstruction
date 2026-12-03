import sys, pickle
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dlib import *
OUT = Path(__file__).resolve().parent.parent
mass = load_mass_dict(); res = {}
for k in KS:
    sel = SEL[k]; un = np.setdiff1d(np.arange(55), sel)
    for O in FIRES:
        b, lx, ly, T = outer_ctx(mass, O, k)
        ws = walls([O])
        for w in ws:
            y = mass[w]
            r = {"correct": gamma_candidate(y, sel, lx, ly, T, photo_variant(w, b, "correct")), "swap": {}}
            for d in ws:
                if d != w: r["swap"][d] = gamma_candidate(y, sel, lx, ly, T, photo_variant(w, b, "swap", d))
            res[(k, O, w)] = r
    print("done k", k, flush=True)
pickle.dump(res, open(OUT / "fsri_raw.pkl", "wb"))
