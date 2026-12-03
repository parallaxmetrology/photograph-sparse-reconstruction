"""Shared FSRI definitions for the nested study. Same kriging, selection S, features and kernel grid as
sampling-20261201/src/run.py; every outcome-dependent step takes an explicit mass dict and an explicit set of fitting groups."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent.parent
WT = ROOT / "wall-test"
sys.path.insert(0, str(WT / "src"))
from common import XM, YM, walls, load_mass, CHARRED, UNCHARRED          # noqa: E402
FIRES = CHARRED + UNCHARRED
FE = np.load(ROOT / "sampling-20261201/features.npz")
XY = np.array([(x, y) for y in YM for x in XM], float)
D2 = ((XY[:, None, :] - XY[None, :, :]) ** 2).sum(-1)
DX = np.abs(XY[:, None, 0] - XY[None, :, 0]); DY = np.abs(XY[:, None, 1] - XY[None, :, 1])
KS = [5, 8, 12]
LX, LY = [8, 16, 24], [16, 32, 48]
NUG = 1e-3
CENTRE = int(np.argmin(((XY - XY.mean(0)) ** 2).sum(1)))
ALLW = walls(FIRES)
zs = lambda v: (v - v.mean()) / (v.std() + 1e-12)
feat = {w: dict(f1=zs(FE[w][:, 0]), f2=zs(FE[w][:, 1])) for w in ALLW}
MASS0 = {w: v.ravel() for w, v in load_mass().items()}


def load_mass_dict():
    return {w: v.copy() for w, v in MASS0.items()}


def kern(lx, ly):
    return np.exp(-0.5 * ((DX / lx) ** 2 + (DY / ly) ** 2))


KC = {(lx, ly): kern(lx, ly) for lx in LX for ly in LY}


def recon(idx, y, lx, ly, h=None):
    K = KC[(lx, ly)]; idx = np.asarray(idx)
    Ki = np.linalg.pinv(K[np.ix_(idx, idx)] + NUG * np.eye(len(idx)))
    X = np.ones((len(idx), 1)) if h is None else np.c_[np.ones(len(idx)), h[idx]]
    Xa = np.ones((55, 1)) if h is None else np.c_[np.ones(55), h]
    beta = np.linalg.pinv(X.T @ Ki @ X) @ (X.T @ Ki @ y)
    p = Xa @ beta + K[:, idx] @ Ki @ (y - X @ beta)
    p[idx] = y
    return p


def farthest(d, start, k):
    sel = [start]
    while len(sel) < k:
        m = d[:, sel].min(1); m[sel] = -1
        sel.append(int(np.argmax(m)))
    return sel


SEL = {k: farthest(np.sqrt(D2), CENTRE, k) for k in KS}      # coordinate-only; nested in budget


def fit_prior(mass, groups):
    """Image-index coefficients from walls of the given fire types (as in run.py)."""
    A, B = [], []
    for w in ALLW:
        if w[:4] in groups:
            A.append(np.c_[feat[w]["f1"], feat[w]["f2"]]); B.append(mass[w] - mass[w].mean())
    return np.linalg.lstsq(np.vstack(A), np.concatenate(B), rcond=None)[0]


def fit_kernel(mass, groups, k):
    best = None
    for lx in LX:
        for ly in LY:
            e = np.mean([np.sqrt(np.mean((recon(SEL[k], mass[w][SEL[k]], lx, ly) - mass[w]) ** 2)) for w in ALLW if w[:4] in groups])
            if best is None or e < best[0]: best = (e, lx, ly)
    return best[1], best[2]


def index_h(w, b):
    return feat[w]["f1"] * b[0] + feat[w]["f2"] * b[1]


def record(w, k, mass, b, lx, ly, arrays=False):
    """Warning inputs use only the k measured values; scores use the full field."""
    y = mass[w]; h = index_h(w, b); sel = np.array(SEL[k]); un = np.setdiff1d(np.arange(55), sel)
    ym = y[sel]
    pl = recon(sel, ym, lx, ly); pi = recon(sel, ym - h[sel], lx, ly) + h; pi[sel] = ym
    ll, li, pl_loo, pi_loo = [], [], [], []
    for j in range(k):
        rest = np.delete(sel, j); t = sel[j]; yr = y[rest]
        a = recon(rest, yr, lx, ly)[t]; c = (recon(rest, yr - h[rest], lx, ly) + h)[t]
        ll.append((a - y[t]) ** 2); li.append((c - y[t]) ** 2); pl_loo.append(a); pi_loo.append(c)
    l0, l1 = float(np.sqrt(np.mean(ll))), float(np.sqrt(np.mean(li)))
    hy = float(np.corrcoef(h[sel], ym)[0, 1]) if h[sel].std() > 0 and ym.std() > 0 else 0.0
    rec = dict(wall=w, fire=w[:4], k=k, flag=l1 - l0, loo_loc=l0, loo_img=l1, sd=float(ym.std()), corr=hy,
               loc=float(np.sqrt(np.mean((pl - y) ** 2))), img=float(np.sqrt(np.mean((pi - y) ** 2))),
               loc_un=float(np.sqrt(np.mean((pl[un] - y[un]) ** 2))), img_un=float(np.sqrt(np.mean((pi[un] - y[un]) ** 2))))
    if arrays:
        rec["_pl"], rec["_pi"], rec["_h"], rec["_sel"], rec["_pl_loo"], rec["_pi_loo"] = pl, pi, h, sel, np.array(pl_loo), np.array(pi_loo)
    return rec


# -------- shared comparator machinery (works for FSRI and Swedish records)
def group_mean(vals, groups):
    """Equal-group mean of the per-group means."""
    gs = sorted(set(groups)); return float(np.mean([np.mean([v for v, g in zip(vals, groups) if g == gg]) for gg in gs]))


def thresholds_for(x):
    u = sorted(set(float(v) for v in x))
    return [-np.inf] + [(a + b) / 2 for a, b in zip(u[:-1], u[1:])] + [np.inf]


def fit_cut(train, key, direction):
    """Trust image when direction*x < direction*t (direction +1: x < t; -1: x > t). Endpoints included (inf: always image, -inf: always location).
    Fitted on equal-group mean chosen error; ties go to fewer image uses."""
    x = [direction * r[key] for r in train]; groups = [r["group"] for r in train]
    best = None
    for t in thresholds_for(x):
        ch = [r["img"] if xi < t else r["loc"] for xi, r in zip(x, train)]
        m = group_mean(ch, groups); n_img = sum(xi < t for xi in x)
        if best is None or m < best[0] - 1e-12 or (abs(m - best[0]) <= 1e-12 and n_img < best[2]): best = (m, t, n_img)
    return best[1]


def apply_cut(r, key, direction, t):
    return r["img"] if direction * r[key] < t else r["loc"]


def fit_logit(train):
    from sklearn.linear_model import LogisticRegression
    X = np.array([[r["flag"], r["loo_loc"], r["sd"]] for r in train]); yv = np.array([r["loc"] - r["img"] > 0 for r in train])
    mu, sdv = X.mean(0), X.std(0) + 1e-9
    if yv.all() or (~yv).all():
        return ("const", bool(yv.all()))
    lr = LogisticRegression(C=1.0).fit((X - mu) / sdv, yv)
    return ("lr", lr, mu, sdv)


def apply_logit(r, m):
    if m[0] == "const": return r["img"] if m[1] else r["loc"]
    _, lr, mu, sdv = m
    return r["img"] if lr.predict_proba((np.array([[r["flag"], r["loo_loc"], r["sd"]]]) - mu) / sdv)[0, 1] > 0.5 else r["loc"]


def add_rel(recs, eps):
    for r in recs: r["rel"] = r["flag"] / (r["loo_loc"] + eps)


def fit_comparators(train):
    """train: inner records (each with group, flag, loo_loc, sd, corr, loc, img). Returns dict of fitted parameters."""
    eps = 0.05 * float(np.mean([r["loo_loc"] for r in train])); add_rel(train, eps)
    P = {"eps": eps}
    P["raw_t"] = fit_cut(train, "flag", +1)
    P["rel_t"] = fit_cut(train, "rel", +1)
    for key in ("loo_loc", "sd"):
        for d in (+1, -1):
            P[(key, d)] = fit_cut(train, key, d)
    P["corr"] = None
    P["logit"] = fit_logit(train)
    # choose direction per single signal on the training records
    for key in ("loo_loc", "sd", "corr"):
        cands = []
        for d in (+1, -1):
            t = P.get((key, d)) if key != "corr" else fit_cut(train, key, d)
            ch = [apply_cut(r, key, d, t) for r in train]; cands.append((group_mean(ch, [r["group"] for r in train]), d, t))
        m, d, t = min(cands, key=lambda c: c[0])
        P[("sig", key)] = (d, t)
    return P


def predict_all(r, P):
    out = {"loc": r["loc"], "img": r["img"], "ref": r["img"] if r["flag"] < 0 else r["loc"], "oracle": min(r["loc"], r["img"]),
           "rawfit": apply_cut(r, "flag", +1, P["raw_t"])}
    rel = r["flag"] / (r["loo_loc"] + P["eps"]); rr = dict(r, rel=rel)
    out["relfit"] = apply_cut(rr, "rel", +1, P["rel_t"])
    for key, nm in (("loo_loc", "cv"), ("sd", "sd"), ("corr", "corr")):
        d, t = P[("sig", key)]; out[nm] = apply_cut(r, key, d, t)
    out["logit"] = apply_logit(r, P["logit"])
    return out


def trust_of(r, P):
    """for decision counting: which comparators trusted the image."""
    rel = r["flag"] / (r["loo_loc"] + P["eps"])
    t = {"ref": r["flag"] < 0, "rawfit": r["flag"] < P["raw_t"], "relfit": rel < P["rel_t"]}
    for key, nm in (("loo_loc", "cv"), ("sd", "sd"), ("corr", "corr")):
        d, tt = P[("sig", key)]; t[nm] = d * r[key] < tt
    return t
