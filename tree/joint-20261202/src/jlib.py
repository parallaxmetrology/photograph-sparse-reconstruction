"""Arms A-E for FSRI, independent implementation on nested/lib.py kriging. Outcomes enter only through
(a) outer-training groups (prior b, kernel, template T) and (b) the k measured values of the evaluated wall."""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "nested-20261202/src"))
from lib import *   # noqa

NY, NX = len(YM), len(XM)
_W = {}
def Wop(sel, lx, ly):
    key = (tuple(sel), lx, ly)
    if key not in _W:
        _W[key] = np.column_stack([recon(list(sel), np.eye(len(sel))[j], lx, ly) for j in range(len(sel))])
    return _W[key]

def boxfit(A, e, wt):
    sw = np.sqrt(wt)
    r = lsq_linear(A * sw[:, None], e * sw, bounds=(0, 1), method="bvls", tol=1e-12)
    return r.x

_ctx = {}
def outer_ctx(mass, O, k):
    train = [f for f in FIRES if f != O]
    key = (id(mass), O, k)
    if key not in _ctx:
        b = fit_prior(mass, train); lx, ly = fit_kernel(mass, train, k)
        T = np.mean([mass[w] for w in walls(train)], axis=0)
        _ctx[key] = (b, lx, ly, T)
    return _ctx[key]

def photo_variant(w, b, tag, donor=None):
    f1, f2 = feat[w]["f1"], feat[w]["f2"]
    if tag == "swap":
        f1, f2 = feat[donor]["f1"], feat[donor]["f2"]
    h = f1 * b[0] + f2 * b[1]
    g = h.reshape(NY, NX)
    if tag == "lr": g = g[:, ::-1]
    if tag == "ud": g = g[::-1]
    if tag == "rot": g = g[::-1, ::-1]
    return g.ravel().copy()

def arms(y, sel, lx, ly, T, h):
    """y: only y[sel] is read for fitting; full y is used for scoring only."""
    sel = np.array(sel); k = len(sel); un = np.setdiff1d(np.arange(55), sel)
    W = Wop(sel, lx, ly); ys = y[sel]
    base = W @ ys
    P = np.c_[T, h]
    D = P - W @ P[sel]                       # 55x2 residual corrections (T then h)
    ecv = np.zeros(k); dcv = np.zeros((k, 2)); wn = np.zeros(k)
    for j, t in enumerate(sel):
        rest = np.delete(sel, j); Wr = Wop(rest, lx, ly); wr = Wr[t]
        ecv[j] = ys[j] - wr @ y[rest]; dcv[j] = P[t] - wr @ P[rest]; wn[j] = wr @ wr
    out = dict(sel=sel, lx=lx, ly=ly, D=D, base=base, ecv=ecv, dcv=dcv, wn=wn)
    flag = np.sqrt(np.mean((ecv - dcv[:, 1]) ** 2)) - np.sqrt(np.mean(ecv ** 2))
    coefs = {"A": np.zeros(2), "B": np.array([0, float(flag < 0)]), }
    for mode, wt in (("o", np.ones(k)), ("n", 1 / (1 + wn))):
        coefs["C" + mode] = np.array([0, boxfit(dcv[:, [1]], ecv, wt)[0]])
        coefs["D" + mode] = np.array([boxfit(dcv[:, [0]], ecv, wt)[0], 0])
        coefs["E" + mode] = boxfit(dcv, ecv, wt)
    out["flag"] = float(flag); out["coefs"] = coefs
    preds = {n: base + D @ c for n, c in coefs.items()}
    out["preds"] = preds
    if y is not None:
        sc = lambda p, ix: float(np.sqrt(np.mean((p[ix] - y[ix]) ** 2)))
        out["un"] = {n: sc(p, un) for n, p in preds.items()}
        out["all"] = {n: sc(p, np.arange(55)) for n, p in preds.items()}
    return out
