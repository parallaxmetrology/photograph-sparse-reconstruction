import sys, json, pickle
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear
sys.path.insert(0, "/Volumes/Temp_flex/open-questions-20261130/nested-20261202/src")
import nested_swedish as NS
OUT = Path(__file__).resolve().parent.parent
GR, MIX, FEAT, SLABS, MIXES, recon, pick = NS.GR, NS.MIX, NS.FEAT, NS.SLABS, NS.MIXES, NS.recon, NS.pick
KS = [4, 6, 9]
def boxfit(A, e, wt):
    sw = np.sqrt(wt); return lsq_linear(A * sw[:, None], e * sw, bounds=(0, 1), method="bvls", tol=1e-12).x
_W = {}
def Wop(sel):
    key = tuple(sel)
    if key not in _W: _W[key] = np.column_stack([recon(np.array(sel), np.eye(len(sel))[j]) for j in range(len(sel))])
    return _W[key]
def arms(y, sel, T, h):
    sel = np.array(sel); k = len(sel); un = np.setdiff1d(np.arange(42), sel); W = Wop(sel); ys = y[sel]; base = W @ ys
    P = np.c_[T, h]; D = P - W @ P[sel]; ecv = np.zeros(k); dcv = np.zeros((k, 2))
    for j, t in enumerate(sel):
        rest = np.delete(sel, j); wr = Wop(rest)[t]; ecv[j] = ys[j] - wr @ y[rest]; dcv[j] = P[t] - wr @ P[rest]
    co = {"A": np.zeros(2), "Co": np.array([0, boxfit(dcv[:, [1]], ecv, np.ones(k))[0]]), "Do": np.array([boxfit(dcv[:, [0]], ecv, np.ones(k))[0], 0]), "Eo": boxfit(dcv, ecv, np.ones(k))}
    preds = {n: base + D @ c for n, c in co.items()}
    return dict(coefs=co, un={n: float(np.sqrt(np.mean((p[un] - y[un]) ** 2))) for n, p in preds.items()}, al={n: float(np.sqrt(np.mean((p - y) ** 2))) for n, p in preds.items()}, D=D, dcv=dcv, ecv=ecv, un_idx=un)
res = {}; grids = {s: g.ravel().astype(float) for s, g in GR.items()}
print("grids available:", sorted(grids), " registrable (photo):", SLABS)
for k in KS:
    sel = pick(k)
    for O in MIXES:
        train = [m for m in MIXES if m != O]
        b = NS.fit_prior({s: g for s, g in grids.items()}, train)
        T = np.mean([grids[s] for s in grids if MIX[s] != O], axis=0)
        for s in [s for s in SLABS if MIX[s] == O]:
            y = grids[s]; r = {"correct": arms(y, sel, T, FEAT[s] @ b)}
            g = FEAT[s].reshape(6, 7, -1) if False else None
            r["swap"] = {d: arms(y, sel, T, FEAT[d] @ b) for d in SLABS if MIX[d] == O and d != s}
            hh = (FEAT[s] @ b).reshape(6, 7)
            r["lr"] = arms(y, sel, T, hh[:, ::-1].ravel()); r["ud"] = arms(y, sel, T, hh[::-1].ravel())
            res[(k, O, s)] = r
pickle.dump(res, open(OUT / "swedish_raw.pkl", "wb"))
R = {}
for k in KS:
    def mixmean(fn): return {O: float(np.mean([fn(res[(k, O, s)]) for s in SLABS if MIX[s] == O])) for O in MIXES}
    A = mixmean(lambda r: r["correct"]["un"]["A"]); D = mixmean(lambda r: r["correct"]["un"]["Do"]); E = mixmean(lambda r: r["correct"]["un"]["Eo"]); C = mixmean(lambda r: r["correct"]["un"]["Co"])
    sw = mixmean(lambda r: float(np.mean([v["un"]["Eo"] for v in r["swap"].values()])) if r["swap"] else np.nan)
    lr = mixmean(lambda r: r["lr"]["un"]["Eo"]); ud = mixmean(lambda r: r["ud"]["un"]["Eo"])
    m = lambda d: float(np.nanmean(list(d.values())))
    R[k] = dict(A=m(A), C=m(C), D=m(D), E=m(E), swap=m(sw), lr=m(lr), ud=m(ud), mixes=dict(A=A, D=D, E=E, swap=sw), E_minus_D_by_mix={O: D[O] - E[O] for O in MIXES},
                mean_b={O: float(np.mean([res[(k, O, s)]["correct"]["coefs"]["Eo"][1] for s in SLABS if MIX[s] == O])) for O in MIXES},
                n_slabs_harmed=int(sum(res[(k, MIX[s], s)]["correct"]["un"]["Eo"] > res[(k, MIX[s], s)]["correct"]["un"]["Do"] for s in SLABS)),
                worst_slab_harm=float(min(res[(k, MIX[s], s)]["correct"]["un"]["Do"] - res[(k, MIX[s], s)]["correct"]["un"]["Eo"] for s in SLABS)))
    elig = [O for O in MIXES if not np.isnan(sw[O])]
    R[k]["swap_eligible_mixes"] = elig
    R[k]["on_eligible"] = dict(E=float(np.mean([E[O] for O in elig])), swap=float(np.mean([sw[O] for O in elig])), D=float(np.mean([D[O] for O in elig])), A=float(np.mean([A[O] for O in elig])))
    al = lambda key: float(np.mean([np.mean([res[(k, O, s)]["correct"]["al"][key] for s in SLABS if MIX[s] == O]) for O in MIXES]))
    R[k]["all_cell"] = {key: al(key) for key in ("A", "Co", "Do", "Eo")}
    print("  all-cell (Codex scoring):", {a: round(v, 3) for a, v in R[k]["all_cell"].items()}, " eligible-mix:", {a: round(v, 3) for a, v in R[k]["on_eligible"].items()}, elig)
    print(k, {a: round(R[k][a], 3) for a in ("A", "C", "D", "E", "swap", "lr", "ud")}, "E-D by mix", {O: round(v, 2) for O, v in R[k]["E_minus_D_by_mix"].items()}, "slabs harmed", R[k]["n_slabs_harmed"], "of", len(SLABS))
json.dump(R, open(OUT / "result_swedish.json", "w"), indent=1)
