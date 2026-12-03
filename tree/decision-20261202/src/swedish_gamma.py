import sys, json, pickle
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "nested-20261202/src"))
import nested_swedish as NS
OUT = Path(__file__).resolve().parent.parent
GR, MIX, FEAT, SLABS, MIXES, recon, pick = NS.GR, NS.MIX, NS.FEAT, NS.SLABS, NS.MIXES, NS.recon, NS.pick
KS = [4, 6, 9]; TOL = 1e-12
def boxfit(A, e): return lsq_linear(A, e, bounds=(0, 1), method="bvls", tol=1e-12).x
_W = {}
def Wop(sel):
    key = tuple(sel)
    if key not in _W: _W[key] = np.column_stack([recon(np.array(sel), np.eye(len(sel))[j]) for j in range(len(sel))])
    return _W[key]
def arms(y, sel, T, h):
    sel = np.array(sel); k = len(sel); W = Wop(sel); ys = y[sel]; base = W @ ys; P = np.c_[T, h]; D = P - W @ P[sel]
    ecv = np.zeros(k); dcv = np.zeros((k, 2))
    for j, t in enumerate(sel):
        rest = np.delete(sel, j); wr = Wop(rest)[t]; ecv[j] = ys[j] - wr @ y[rest]; dcv[j] = P[t] - wr @ P[rest]
    cD = np.array([boxfit(dcv[:, [0]], ecv)[0], 0]); cE = boxfit(dcv, ecv)
    return base + D @ cD, base + D @ cE
def cand(y, sel, T, h):
    sel = np.array(sel); e = np.zeros(len(sel)); q = np.zeros(len(sel))
    for j, t in enumerate(sel):
        Dj, Ej = arms(y, np.delete(sel, j), T, h); e[j] = y[t] - Dj[t]; q[j] = Ej[t] - Dj[t]
    den = float(q @ q); g = 0.0 if den < TOL else float(np.clip(e @ q / den, 0, 1))
    D, E = arms(y, sel, T, h); return dict(gamma=g, D=D, E=E, C=D + g * (E - D))
grids = {s: g.ravel().astype(float) for s, g in GR.items()}; rm = lambda a: float(np.sqrt(np.mean(a ** 2)))
R = {}
for k in KS:
    sel = pick(k); un = np.setdiff1d(np.arange(42), sel); rows = []
    for O in MIXES:
        train = [m for m in MIXES if m != O]; b = NS.fit_prior(grids, train); T = np.mean([grids[s] for s in grids if MIX[s] != O], axis=0)
        for s in [s for s in SLABS if MIX[s] == O]:
            y = grids[s]; c = cand(y, sel, T, FEAT[s] @ b); don = [cand(y, sel, T, FEAT[d] @ b) for d in SLABS if MIX[d] == O and d != s]
            sc = lambda p: rm((p - y)[un])
            rows.append(dict(slab=s, mix=O, gamma=c["gamma"], D=sc(c["D"]), E=sc(c["E"]), C=sc(c["C"]), Cdon=float(np.mean([sc(v["C"]) for v in don])) if don else None))
    mixmean = lambda a: {O: float(np.mean([r[a] for r in rows if r["mix"] == O])) for O in MIXES}
    D, E, C = mixmean("D"), mixmean("E"), mixmean("C"); m = lambda d: float(np.mean(list(d.values())))
    R[k] = dict(D=m(D), E=m(E), C=m(C), C_minus_D_by_mix={O: C[O] - D[O] for O in MIXES}, slabs_harmed_C=int(sum(r["C"] > r["D"] + 1e-9 for r in rows)), slabs_harmed_E=int(sum(r["E"] > r["D"] + 1e-9 for r in rows)), n=len(rows), mean_gamma=float(np.mean([r["gamma"] for r in rows])), rows=rows)
    print(k, "D %.3f E %.3f C %.3f" % (R[k]["D"], R[k]["E"], R[k]["C"]), "harmed C/E", R[k]["slabs_harmed_C"], R[k]["slabs_harmed_E"], "of", len(rows), "mean gamma %.2f" % R[k]["mean_gamma"])
json.dump(R, open(OUT / "result_swedish.json", "w"), indent=1)
