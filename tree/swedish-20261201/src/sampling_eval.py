"""Run ../PROTOCOL_SAMPLING.md once. Writes result_sampling.json; refuses to overwrite."""
import json, sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image
H = Path(__file__).resolve().parent.parent
OUT = H / "result_sampling.json"
if OUT.exists(): sys.exit("result exists: scored once")
base = H.parent / "rilem-20261201"
inv = {r["id"]: r for r in json.loads((base / "photo_inventory.json").read_text())}
reg = json.loads((H / "registration.json").read_text())["slabs"]
grids = {g["specimen"]: np.array(g["depth_mm"], float) for g in json.loads((H / "audit_copy/small-slab-grids.json").read_text())}
MIX = {"A2": "A", "A5": "A", "B1": "B", "B2": "B", "C1": "C", "C2": "C", "D1": "D", "D2": "D", "H1": "H"}
LIB = {"A2": 587, **{k: v["library_id"] for k, v in reg.items()}}
W, HT = 500.0, 400.0
XS = np.array([(j / 6 * W, i / 5 * HT) for i in range(6) for j in range(7)])           # row-major, 42 points (mm)
D = np.sqrt(((XS[:, None] - XS[None]) ** 2).sum(-1))
DX, DY = np.abs(XS[:, None, 0] - XS[None, :, 0]), np.abs(XS[:, None, 1] - XS[None, :, 1])
CENTRE = int(np.argmin(((XS - [W / 2, HT / 2]) ** 2).sum(1)))
CEN_D = np.sqrt(((XS - [W / 2, HT / 2]) ** 2).sum(1)); CENTRALITY = 1 - CEN_D / CEN_D.max()
KS = [4, 6, 9]; NUG = 1e-3
lin = lambda v: np.where(v / 255 <= .04045, v / 255 / 12.92, ((v / 255 + .055) / 1.055) ** 2.4)
LUM = np.array([.2126, .7152, .0722])
IMG = {}


def image(name):
    if name not in IMG:
        IMG[name] = np.asarray(Image.open(base / inv[LIB[name]]["file"]).convert("RGB"), np.uint8)
    return IMG[name]


def features(name, corners, orient=(False, False)):
    """42 x 3 raw features f1, f2, g for the slab, table order; orient = (flip_lr, flip_ud) of the table against the geometry."""
    img = image(name); q = np.array(corners, np.float32)
    Hm = cv2.getPerspectiveTransform(np.array([[0, 0], [W, 0], [W, HT], [0, HT]], np.float32), q)
    masks = reg[name]["masks"]; out = np.zeros((42, 3))
    dx, dy = W / 6, HT / 5; L = 24
    for p in range(42):
        i, j = divmod(p, 7)
        ii = 5 - i if orient[1] else i; jj = 6 - j if orient[0] else j
        x0, x1 = max(jj * dx - dx / 2, 0), min(jj * dx + dx / 2, W); y0, y1 = max(ii * dy - dy / 2, 0), min(ii * dy + dy / 2, HT)
        gx, gy = np.meshgrid(np.linspace(x0, x1, L), np.linspace(y0, y1, L))
        pts = cv2.perspectiveTransform(np.stack([gx.ravel(), gy.ravel()], 1)[None].astype(np.float32), Hm)[0]
        ok = np.ones(len(pts), bool)
        for m in masks: ok &= ~((pts[:, 0] >= m[0]) & (pts[:, 0] <= m[2]) & (pts[:, 1] >= m[1]) & (pts[:, 1] <= m[3]))
        ok &= (pts[:, 0] >= 0) & (pts[:, 0] < img.shape[1] - 1) & (pts[:, 1] >= 0) & (pts[:, 1] < img.shape[0] - 1)
        if ok.sum() < 8: out[p] = np.nan; continue
        px = lin(img[pts[ok, 1].round().astype(int), pts[ok, 0].round().astype(int)].astype(float))
        med = np.median(px, 0); Y = np.maximum(px @ LUM, 1e-6)
        out[p] = [np.log(med[0] / med[2]), -np.log10(med @ LUM), (-np.log10(Y)).std()]
    for c in range(3):
        out[np.isnan(out[:, c]), c] = np.nanmean(out[:, c])
    f = np.zeros((42, 3))
    f[:, 0] = (out[:, 0] - out[:, 0].mean()) / (out[:, 0].std() + 1e-12); f[:, 1] = (out[:, 1] - out[:, 1].mean()) / (out[:, 1].std() + 1e-12)
    f[:, 2] = np.argsort(np.argsort(out[:, 2], kind="stable"), kind="stable") / 41
    return f


def kernel(sx=1.0, sy=1.0):
    return np.exp(-0.5 * ((DX / (0.6 * W * sx)) ** 2 + (DY / (0.55 * HT * sy)) ** 2))


KER = {s: kernel(s, s) for s in (0.5, 1.0, 2.0)}


def recon(idx, y, s=1.0):
    K = KER[s]; idx = np.array(idx)
    Ki = np.linalg.pinv(K[np.ix_(idx, idx)] + NUG * np.eye(len(idx)))
    one = np.ones(len(idx)); mu = (one @ Ki @ y) / (one @ Ki @ one)
    p = mu + K[:, idx] @ Ki @ (y - mu); p[idx] = y
    return p


def score(y, idx, s=1.0):
    p = recon(idx, y[idx], s); un = np.setdiff1d(np.arange(42), idx)
    return dict(rmse=float(np.sqrt(np.mean((p - y) ** 2))), rmse_unmeasured=float(np.sqrt(np.mean((p[un] - y[un]) ** 2))), max_err=float(abs(p.max() - y.max())))


def pick(k, fs=None, lam=0.0, geom=False):
    sel = [CENTRE]
    while len(sel) < k:
        a = D[:, sel].min(1); a[sel] = 0; sc = a / a.max()
        if geom: sc = sc + lam * CENTRALITY
        if fs is not None:
            dft = np.sqrt(((fs[:, None] - fs[None]) ** 2).sum(-1)); b = dft[:, sel].min(1); b[sel] = 0; sc = sc + lam * b / max(b.max(), 1e-12)
        sc[sel] = -1; sel.append(int(np.argmax(sc)))
    return sel


res = {"slabs": {}, "orient": {}, "jitter": {}, "scale": {}}
rng = np.random.default_rng(1)
SL = list(grids)
for name in SL:
    y = grids[name].ravel(); res["slabs"][name] = {}
    fs = None
    if name in reg:
        f = features(name, reg[name]["corners"]); fs = f[:, :2]
    for k in KS:
        r = {"regular": score(y, pick(k)), "geometry": score(y, pick(k, lam=0.25, geom=True))}
        if fs is not None:
            r["C"] = score(y, pick(k, fs, 0.25)); r["C05"] = score(y, pick(k, fs, 0.05))
        draws = [score(y, list(rng.choice(42, k, replace=False))) for _ in range(200)]
        r["random"] = {m: float(np.mean([d[m] for d in draws])) for m in ("rmse", "rmse_unmeasured", "max_err")}
        r["random_p5_p95"] = [float(np.percentile([d["rmse"] for d in draws], 5)), float(np.percentile([d["rmse"] for d in draws], 95))]
        r["random_draws_rmse"] = [d["rmse"] for d in draws]
        res["slabs"][name][k] = r
        for s in (0.5, 2.0):
            rs = {"regular": score(y, pick(k), s)["rmse"], "geometry": score(y, pick(k, lam=0.25, geom=True), s)["rmse"]}
            if fs is not None: rs["C"] = score(y, pick(k, fs, 0.25), s)["rmse"]; rs["C05"] = score(y, pick(k, fs, 0.05), s)["rmse"]
            rs["random"] = float(np.mean([score(y, list(rng.choice(42, k, replace=False)), s)["rmse"] for _ in range(100)]))
            res["scale"].setdefault(name, {}).setdefault(str(s), {})[k] = rs
# orientation sensitivity (image-guided arm only)
for name in reg:
    y = grids[name].ravel()
    for tag, o in (("as_printed", (False, False)), ("flip_lr", (True, False)), ("flip_ud", (False, True)), ("rot180", (True, True))):
        fs = features(name, reg[name]["corners"], o)[:, :2]
        res["orient"].setdefault(name, {})[tag] = {k: {"C": score(y, pick(k, fs, 0.25))["rmse"], "C05": score(y, pick(k, fs, 0.05))["rmse"]} for k in KS}
# corner jitter (image-guided arm only)
rj = np.random.default_rng(7)
for name in reg:
    y = grids[name].ravel(); c0 = np.array(reg[name]["corners"], float); sd = reg[name]["sd_frac"]
    wpx = np.linalg.norm(c0[1] - c0[0]); hpx = np.linalg.norm(c0[3] - c0[0]); acc = {k: {"C": [], "C05": []} for k in KS}
    for _ in range(200):
        c = c0 + np.stack([rj.normal(0, sd * wpx, 4), rj.normal(0, sd * hpx, 4)], 1)
        fs = features(name, c)[:, :2]
        for k in KS:
            acc[k]["C"].append(score(y, pick(k, fs, 0.25))["rmse"]); acc[k]["C05"].append(score(y, pick(k, fs, 0.05))["rmse"])
    res["jitter"][name] = {k: {m: [float(np.mean(v)), float(np.percentile(v, 5)), float(np.percentile(v, 95))] for m, v in acc[k].items()} for k in KS}
res["mix"] = MIX; res["grid_stats"] = {n: dict(mean=float(g.mean()), max=float(g.max())) for n, g in grids.items()}
OUT.write_text(json.dumps(res)); print("written")
