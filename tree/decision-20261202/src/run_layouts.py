import sys, pickle, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from layouts import *
import jlib
OUT = Path(__file__).resolve().parent.parent
mass = load_mass_dict(); LAY = dict(A=layout_A, B=layout_B, P=layout_P); res = {}
orig = {k: list(L.SEL[k]) for k in KS}
for k in KS:
    sets = {n: f(k) for n, f in LAY.items()}; common = np.setdiff1d(np.arange(55), np.unique(np.concatenate(list(sets.values()))))
    for n, sel in sets.items():
        L.SEL[k][:] = sel; jlib._ctx.clear()
        own = np.setdiff1d(np.arange(55), sel)
        for O in FIRES:
            b, lx, ly, T = outer_ctx(mass, O, k)
            for w in walls([O]):
                y = mass[w]; r = gamma_candidate(y, sel, lx, ly, T, photo_variant(w, b, "correct"))
                dn = [gamma_candidate(y, sel, lx, ly, T, photo_variant(w, b, "swap", d)) for d in walls([O]) if d != w]
                res[(k, n, O, w)] = dict(sel=sel, common=common, own=own, gamma=r["gamma"], D=r["D"], E=r["E"], C=r["pred"], Cdon=[v["pred"] for v in dn], Edon=[v["E"] for v in dn])
    L.SEL[k][:] = orig[k]
pickle.dump(res, open(OUT / "layout_raw.pkl", "wb")); print("done")
