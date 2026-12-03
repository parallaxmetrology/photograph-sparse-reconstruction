"""Second-pass audit, written AFTER the frozen scores and the first diagnostics. Changes no verdict."""
import io, json
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt, map_coordinates
from common import *

SC = json.loads((ROOT / "run/score.json").read_text())
mass = load_mass(); zf = open_damage()
W = walls(CHARRED)
field = {w: refine(mass[w], *SC["method"]) for w in walls(CHARRED + UNCHARRED)}
area = {w: load_mask(zf, w, "area")[0] >= 0.5 for w in W}
line = {w: load_mask(zf, w, "line")[0] for w in W}
ROW = {r["wall"]: r for r in SC["rows"]}
iou = lambda a, b: float((a & b).sum() / (a | b).sum()) if (a | b).any() else float("nan")
others = lambda held: [f for f in CHARRED if f != held]
fire_stat = lambda per_wall, fires: float(np.mean([np.mean([per_wall[w] for w in walls([f])]) for f in fires]))
out = {}

# 1. IoU recomputed independently at 0.1 in. with its own mask reader and bilinear field
def fine_mask(w):
    n = [x for x in zf.namelist() if x.endswith(f"{w}_damage_mask_area.png") and "__MACOSX" not in x][0]
    red = Image.open(io.BytesIO(zf.read(n))).convert("RGB").getchannel("R")
    s = 60; off = 0.875
    H = red.height
    box = (round((4 + off) * s), H - round((92 + off) * s), round((44 + off) * s), H - round((4 + off) * s))
    return np.asarray(red.crop(box).resize((400, 880), Image.BOX))[::-1] < (153 + 255) / 2
xf = 4 + (np.arange(400) + 0.5) * 0.1; yf = 4 + (np.arange(880) + 0.5) * 0.1
cj, ri = np.meshgrid((xf - XC[0]) / CELL, (yf - YC[0]) / CELL)
ind = {}
for w in W:
    f = map_coordinates(field[w], [ri, cj], order=1, mode="nearest")
    ind[w] = iou(f >= ROW[w]["t"], fine_mask(w))
out["independent_iou"] = ind
out["independent_max_diff"] = max(abs(ind[w] - ROW[w]["iou_mass"]) for w in W)

# 2. boundary distance without the straight edges that the region limit creates
def edge(a):
    e = a & ~binary_erosion(a, border_value=1)       # cells on the region limit no longer count
    return e
def bdist(a, b):
    ea, eb = edge(a), edge(b)
    da, db = distance_transform_edt(~ea), distance_transform_edt(~eb)
    return float(0.5 * (db[ea].mean() + da[eb].mean()) * CELL)
tmpl = lambda held: sum(area[t].astype(int) for t in walls(others(held))) >= 6
out["distance"] = {w: dict(mass=bdist(field[w] >= ROW[w]["t"], area[w]), template=bdist(tmpl(w[:4]), area[w]),
                           mass_first=ROW[w]["dist_mass"], template_first=ROW[w]["dist_template"]) for w in W}

# 3. no interpolation: each 8 in. piece keeps its own weighed value
def blocks(m):
    j = np.clip(((XC - 4) // 8).astype(int), 0, 4); i = np.clip(((YC - 4) // 8).astype(int), 0, 10)
    return m[np.ix_(i, j)]
bf = {w: blocks(mass[w]) for w in W}
blm = {w: line_mean(bf[w], line[w]) for w in W}
out["blocks"] = {w: iou(bf[w] >= fire_stat(blm, others(w[:4])), area[w]) for w in W}

# 4. a relative rule: threshold = k x the wall's own peak, k learned on the other four fires
peak = {w: float(field[w].max()) for w in field}
ratio = {w: SC["line_means"][w] / peak[w] for w in W}
out["relative"] = {w: iou(field[w] >= fire_stat(ratio, others(w[:4])) * peak[w], area[w]) for w in W}
out["relative_uncharred_fraction"] = {w: float((field[w] >= fire_stat(ratio, CHARRED) * peak[w]).mean()) for w in walls(UNCHARRED)}

# 5. registration: no centring offset
def shifted(w):
    n = [x for x in zf.namelist() if x.endswith(f"{w}_damage_mask_area.png") and "__MACOSX" not in x][0]
    a = np.asarray(Image.open(io.BytesIO(zf.read(n))).convert("RGB").getchannel("R"))[::-1] < 204
    return {off: np.array([[a[int(round((y - .25 + off) * 60)):int(round((y - .25 + off) * 60)) + 30,
                              int(round((x - .25 + off) * 60)):int(round((x - .25 + off) * 60)) + 30].mean() for x in XC] for y in YC]) >= .5
            for off in (0.0, 1.75)}
reg = {w: shifted(w) for w in W}
out["registration"] = {str(off): {w: iou(field[w] >= ROW[w]["t"], reg[w][off]) for w in W} for off in (0.0, 1.75)}

# 6. how close the uncharred walls come to the char values
out["margin"] = dict(lowest_wall_line_mean=min(SC["line_means"].items(), key=lambda kv: kv[1]),
                     highest_uncharred_interp=max(((w, peak[w]) for w in walls(UNCHARRED)), key=lambda kv: kv[1]),
                     uncharred_fraction_at={f"{t:.1f}": max(float((field[w] >= t).mean()) for w in walls(UNCHARRED)) for t in (10.0, 11.0, 11.9, 12.0, 12.6, 13.0)})

# 7. every peak statement in the report text against the data (upper figure quoted in the text)
text_upper = dict(BURN=27, CRIB=23, CRIF=23, GASA=15, GASB=26, HEPT=26, UPCH=13)
out["text_vs_data"] = {f: dict(text=v, data=[float(mass[w].max()) for w in walls([f])]) for f, v in text_upper.items()}
(ROOT / "run/audit.json").write_text(json.dumps(out, indent=1))

m = lambda d: float(np.mean(list(d.values())))
n70 = lambda d: sum(v >= .7 for v in d.values())
print("independent IoU max diff %.4f" % out["independent_max_diff"], "| >=0.70:", n70(ind))
for f in CHARRED:
    ws = walls([f]); g = lambda d: " ".join(f"{d[w]:.2f}" for w in ws)
    print(f, "frozen", " ".join(f"{ROW[w]['iou_mass']:.2f}" for w in ws), "| allfire", " ".join(f"{ROW[w]['iou_all_fire_t']:.2f}" for w in ws),
          "| blocks", g(out["blocks"]), "| relative", g(out["relative"]), "| off0", g(out["registration"]["0.0"]), "| off1.75", g(out["registration"]["1.75"]))
    print("     dist first", " ".join(f"{ROW[w]['dist_mass']:.2f}" for w in ws), "corrected", " ".join(f"{out['distance'][w]['mass']:.2f}" for w in ws),
          "| template corrected", " ".join(f"{out['distance'][w]['template']:.1f}" for w in ws))
for k in ("blocks", "relative"):
    print(k, "mean %.3f" % m(out[k]), ">=0.70", n70(out[k]))
print("allfire mean %.3f" % np.mean([r["iou_all_fire_t"] for r in SC["rows"]]), "held mean %.3f" % np.mean([r["iou_mass"] for r in SC["rows"]]))
print({k: "%.3f" % m(v) for k, v in out["registration"].items()})
print("relative rule on uncharred", {w: round(v, 3) for w, v in out["relative_uncharred_fraction"].items()})
print(out["margin"])
