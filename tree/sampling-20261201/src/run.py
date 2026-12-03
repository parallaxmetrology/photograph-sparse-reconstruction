"""Run ../ANALYSIS_PLAN.md once. Refuses to overwrite result.json."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent.parent
WT = HERE.parent / "wall-test"
sys.path.insert(0, str(WT / "src"))
from common import XM, YM, walls, load_mass, CHARRED, UNCHARRED
OUT = HERE / "result.json"
if OUT.exists():
    sys.exit("result exists: scored once")
FIRES = CHARRED + UNCHARRED
mass = {w: v.ravel() for w, v in load_mass().items()}            # row-major: y index outer, x inner
FE = np.load(HERE / "features.npz")
XY = np.array([(x, y) for y in YM for x in XM], float)
D2 = ((XY[:, None, :] - XY[None, :, :]) ** 2).sum(-1)
DX = np.abs(XY[:, None, 0] - XY[None, :, 0]); DY = np.abs(XY[:, None, 1] - XY[None, :, 1])
KS = [5, 8, 12]
LX, LY = [8, 16, 24], [16, 32, 48]
WS, LAMS = [0.25, 0.5, 1, 2], [0.25, 0.5, 1, 2]
NUG = 1e-3
CENTRE = int(np.argmin(((XY - XY.mean(0)) ** 2).sum(1)))


def zs(v): return (v - v.mean()) / (v.std() + 1e-12)
def rank01(v): return (np.argsort(np.argsort(v, kind="stable"), kind="stable")) / (len(v) - 1)


feat = {}
for w in walls(FIRES):
    f = FE[w]
    feat[w] = dict(f1=zs(f[:, 0]), f2=zs(f[:, 1]), g=rank01(f[:, 2]))
    feat[w]["FS"] = np.c_[feat[w]["f1"], feat[w]["f2"]]


def kern(lx, ly):
    return np.exp(-0.5 * ((DX / lx) ** 2 + (DY / ly) ** 2))


def recon(idx, y, lx, ly, h=None):
    """Kriging from pieces idx (values y); returns 55 predictions with measured pieces exact."""
    K = kern(lx, ly)
    Kss = K[np.ix_(idx, idx)] + NUG * np.eye(len(idx))
    X = np.ones((len(idx), 1)) if h is None else np.c_[np.ones(len(idx)), h[idx]]
    Xa = np.ones((55, 1)) if h is None else np.c_[np.ones(55), h]
    Ki = np.linalg.pinv(Kss)
    beta = np.linalg.pinv(X.T @ Ki @ X) @ (X.T @ Ki @ y)
    pred = Xa @ beta + K[:, idx] @ Ki @ (y - X @ beta)
    pred[idx] = y
    return pred


def rmse(w, idx, lx, ly, h=None):
    y = mass[w]
    p = recon(np.array(idx), y[idx], lx, ly, h)
    return float(np.sqrt(np.mean((p - y) ** 2))), p


def farthest(cands_feat_dist, start, k):
    sel = [start]
    while len(sel) < k:
        m = cands_feat_dist[:, sel].min(1); m[sel] = -1
        sel.append(int(np.argmax(m)))
    return sel


def sel_S(w, k):
    return farthest(np.sqrt(D2), CENTRE, k)


def sel_F(w, k):
    FS = feat[w]["FS"]; d = np.sqrt(((FS[:, None] - FS[None]) ** 2).sum(-1))
    start = int(np.argmin((FS ** 2).sum(1)))
    return farthest(d, start, k)


def sel_T(w, k, wt):
    g = feat[w]["g"]; dsp = np.sqrt(D2); sel = [int(np.argmax(g))]
    while len(sel) < k:
        m = dsp[:, sel].min(1); m[sel] = 0; sc = m / m.max() + wt * g; sc[sel] = -1
        sel.append(int(np.argmax(sc)))
    return sel


def sel_C(w, k, lam):
    FS = feat[w]["FS"]; dft = np.sqrt(((FS[:, None] - FS[None]) ** 2).sum(-1)); dsp = np.sqrt(D2); sel = [CENTRE]
    while len(sel) < k:
        a = dsp[:, sel].min(1); b = dft[:, sel].min(1); a[sel] = 0; b[sel] = 0
        sc = a / a.max() + lam * b / max(b.max(), 1e-12); sc[sel] = -1
        sel.append(int(np.argmax(sc)))
    return sel


def sel_oracle(w, k, lx, ly):
    y = mass[w]; sel = []
    for _ in range(k):
        best = None
        for c in range(55):
            if c in sel: continue
            e = rmse(w, sel + [c], lx, ly)[0]
            if best is None or e < best[0]: best = (e, c)
        sel.append(best[1])
    return sel


rng = np.random.default_rng(1)
res = {"folds": {}, "walls": {}}
for held in FIRES:
    train = [w for w in walls(FIRES) if w[:4] != held]
    test = walls([held])
    fold = {}
    # image-assisted covariate coefficients from training walls
    A, B = [], []
    for w in train:
        A.append(np.c_[feat[w]["f1"], feat[w]["f2"]]); B.append(mass[w] - mass[w].mean())
    b = np.linalg.lstsq(np.vstack(A), np.concatenate(B), rcond=None)[0]
    fold["b"] = b.tolist()
    hcov = {w: feat[w]["f1"] * b[0] + feat[w]["f2"] * b[1] for w in walls(FIRES)}
    for k in KS:
        # kernel scales on training walls with S selection
        best = None
        for lx in LX:
            for ly in LY:
                e = np.mean([rmse(w, sel_S(w, k), lx, ly)[0] for w in train])
                if best is None or e < best[0]: best = (e, lx, ly)
        _, lx, ly = best
        bw = min(WS, key=lambda wt: np.mean([rmse(w, sel_T(w, k, wt), lx, ly)[0] for w in train]))
        bl = min(LAMS, key=lambda lam: np.mean([rmse(w, sel_C(w, k, lam), lx, ly)[0] for w in train]))
        fold[k] = dict(lx=lx, ly=ly, w=bw, lam=bl, train_S=best[0])
        for w in test:
            y = mass[w]
            sels = {"S": sel_S(w, k), "F": sel_F(w, k), "T": sel_T(w, k, bw), "C": sel_C(w, k, bl)}
            rec = {}
            for m, s in sels.items():
                e, p = rmse(w, s, lx, ly)
                ei, _ = rmse(w, s, lx, ly, hcov[w])
                rec[m] = dict(sel=s, rmse=e, rmse_img=ei)
            rnd = []; rnd_img = []
            for _ in range(200):
                s = list(rng.choice(55, k, replace=False))
                rnd.append(rmse(w, s, lx, ly)[0]); rnd_img.append(rmse(w, s, lx, ly, hcov[w])[0])
            rec["R"] = dict(rmse_mean=float(np.mean(rnd)), rmse_p5=float(np.percentile(rnd, 5)), rmse_p95=float(np.percentile(rnd, 95)), rmse_img_mean=float(np.mean(rnd_img)), draws=[float(v) for v in rnd])
            so = sel_oracle(w, k, lx, ly)
            rec["ORACLE"] = dict(sel=so, rmse=rmse(w, so, lx, ly)[0])
            # common-unmeasured error against S
            for m in ("F", "T", "C"):
                common = np.setdiff1d(np.arange(55), np.union1d(sels["S"], sels[m]))
                pS = recon(np.array(sels["S"]), y[sels["S"]], lx, ly); pM = recon(np.array(sels[m]), y[sels[m]], lx, ly)
                rec[m]["common_unmeasured"] = dict(n=int(len(common)), rmse_S=float(np.sqrt(np.mean((pS[common] - y[common]) ** 2))), rmse_m=float(np.sqrt(np.mean((pM[common] - y[common]) ** 2))))
            rec["sd_mass"] = float(y.std()); rec["lx_ly"] = [lx, ly]
            res["walls"].setdefault(w, {})[k] = rec
    res["folds"][held] = fold
    print(held, {k: fold[k] for k in KS}, flush=True)
OUT.write_text(json.dumps(res))
print("written")
