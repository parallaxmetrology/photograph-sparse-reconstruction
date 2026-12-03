"""Score H1-H4 once, after G0 passes. Refuses to overwrite an existing result."""
import json, sys
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from common import *

out_path = ROOT / "run/score.json"
if out_path.exists():
    sys.exit("run/score.json exists: claims are scored once")
g0 = json.loads((ROOT / "run/g0.json").read_text())
if not g0["passed"]:
    sys.exit("G0 did not pass")
ex, rf = g0["chosen"]["extrap"], g0["chosen"]["refine"]

mass = load_mass()
field = {w: refine(mass[w], ex, rf) for w in walls(CHARRED + UNCHARRED)}
assert all(np.isfinite(f).all() for f in field.values())
zf = open_damage()
area = {w: load_mask(zf, w, "area")[0] >= 0.5 for w in walls(CHARRED)}
line = {w: load_mask(zf, w, "line")[0] for w in walls(CHARRED)}
lm = {w: line_mean(field[w], line[w]) for w in walls(CHARRED)}


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else float("nan")


def boundary_distance(a, b):
    """Mean distance in inches between region boundaries, averaged over both directions."""
    ea, eb = a & ~binary_erosion(a), b & ~binary_erosion(b)
    if not ea.any() or not eb.any():
        return None
    da, db = distance_transform_edt(~ea), distance_transform_edt(~eb)
    return float(0.5 * (db[ea].mean() + da[eb].mean()) * CELL)


def threshold(fires):
    return float(np.mean([np.mean([lm[w] for w in walls([f])]) for f in fires]))


t_all = threshold(CHARRED)
rows = []
for held in CHARRED:
    others = [f for f in CHARRED if f != held]
    t = threshold(others)
    train = walls(others)
    template = sum(area[w].astype(int) for w in train) >= 6
    for w in walls([held]):
        obs, pred = area[w], field[w] >= t
        sweep = [(iou(field[w] >= s, obs), float(s)) for s in np.arange(0, 35.001, 0.05)]
        best = max(sweep)
        rows.append(dict(wall=w, fire=held, t=t,
                         iou_mass=iou(pred, obs), iou_template=iou(template, obs),
                         dist_mass=boundary_distance(pred, obs), dist_template=boundary_distance(template, obs),
                         area_obs=float(obs.mean()), area_mass=float(pred.mean()), area_template=float(template.mean()),
                         ceiling_iou=best[0], ceiling_t=best[1], iou_all_fire_t=iou(field[w] >= t_all, obs)))

margin = {r["wall"]: r["iou_mass"] - r["iou_template"] for r in rows}
fire_margin = {f: float(np.mean([margin[w] for w in walls([f])])) for f in CHARRED}
h1 = dict(wins=sum(m > 0 for m in margin.values()), fires_positive=sum(v > 0 for v in fire_margin.values()),
          mean_margin=float(np.mean(list(margin.values()))), fire_margin=fire_margin)
h1["passed"] = bool(h1["wins"] >= 12 and h1["fires_positive"] >= 4 and h1["mean_margin"] >= 0.05)
h2 = dict(at_least_070=sum(r["iou_mass"] >= 0.70 for r in rows))
h2["passed"] = bool(h2["at_least_070"] >= 12)

peaks = {w: float(mass[w].max()) for w in walls(CHARRED + UNCHARRED)}
low_char = min(walls(CHARRED), key=peaks.get)
high_un = max(walls(UNCHARRED), key=peaks.get)
h3 = dict(lowest_charred=[low_char, peaks[low_char]], highest_uncharred=[high_un, peaks[high_un]], peaks=peaks,
          passed=bool(peaks[low_char] <= peaks[high_un]))

band = {w: float(((field[w] >= 12.78) & (field[w] <= 16.94)).mean()) for w in walls(UNCHARRED)}
h4 = dict(band_fraction=band, walls_at_least_5pct=sum(v >= 0.05 for v in band.values()),
          above_all_fire_t={w: float((field[w] >= t_all).mean()) for w in walls(UNCHARRED)})
h4["passed"] = bool(h4["walls_at_least_5pct"] >= 4)

replicate = {f: [iou(area[a], area[b]) for a, b in ((x, y) for i, x in enumerate(walls([f])) for y in walls([f])[i + 1:])]
             for f in CHARRED}
out = dict(method=[ex, rf], t_all=t_all, line_means=lm, rows=rows, H1=h1, H2=h2, H3=h3, H4=h4, replicate_iou=replicate)
out_path.write_text(json.dumps(out, indent=1))
for r in rows:
    print(f"{r['wall']:11s} t {r['t']:5.2f}  mass {r['iou_mass']:.3f}  template {r['iou_template']:.3f}  ceiling {r['ceiling_iou']:.3f}")
for k, v in (("H1", h1), ("H2", h2), ("H3", h3), ("H4", h4)):
    print(k, "PASS" if v["passed"] else "FAIL", {a: b for a, b in v.items() if a not in ("passed", "peaks")})
