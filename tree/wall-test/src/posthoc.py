"""Written and run AFTER the frozen scores were seen. Diagnostics only; changes no verdict."""
import json
import numpy as np
from common import *

score = json.loads((ROOT / "run/score.json").read_text())
mass = load_mass()
zf = open_damage()
area = {w: load_mask(zf, w, "area")[0] >= 0.5 for w in walls(CHARRED)}
line = {w: load_mask(zf, w, "line")[0] for w in walls(CHARRED)}
iou = lambda a, b: float((a & b).sum() / (a | b).sum()) if (a | b).any() else float("nan")
out = {}

# 1. uncharred and charred peaks: raw squares and every interpolation
out["peaks"] = {w: dict(raw=float(mass[w].max()),
                        refined=float(refine(mass[w], "interp", "interp").max()))
                for w in walls(UNCHARRED + CHARRED)}

# 2. rivals that are TOLD something about the held-out wall
rows = []
for r in score["rows"]:
    w, held = r["wall"], r["fire"]
    train = walls([f for f in CHARRED if f != held])
    obs = area[w]
    votes = sum(area[t].astype(float) for t in train)
    X, Y = np.meshgrid(XC, YC)
    tie = votes - 1e-6 * np.hypot(X - 24, Y - 24) / 100          # ties: nearer low centre first
    sized = np.zeros(obs.size, bool)
    sized[np.argsort(-tie.ravel(), kind="stable")[:obs.sum()]] = True
    best_single = max((iou(area[t], obs), t) for t in train)
    rows.append(dict(wall=w, mass=r["iou_mass"], template=r["iou_template"],
                     template_true_size=iou(sized.reshape(obs.shape), obs),
                     best_other_wall=best_single[0], best_other_wall_id=best_single[1]))
out["rivals"] = rows

# 3. other interpolation methods, same held-out rule
alt = {}
for ex in ("linear", "interp"):
    for rf in REFINE:
        field = {w: refine(mass[w], ex, rf) for w in walls(CHARRED)}
        lm = {w: line_mean(field[w], line[w]) for w in field}
        v = {}
        for held in CHARRED:
            t = np.mean([np.mean([lm[w] for w in walls([f])]) for f in CHARRED if f != held])
            for w in walls([held]):
                v[w] = iou(field[w] >= t, area[w])
        alt[f"{ex}/{rf}"] = dict(iou=v, n_070=sum(x >= 0.70 for x in v.values()), mean=float(np.mean(list(v.values()))))
out["interpolation"] = alt

# 4. one fixed threshold for every wall: how sharp is the value?
field = {w: refine(mass[w], "interp", "interp") for w in walls(CHARRED)}
out["sweep"] = {f"{t:.1f}": {f: float(np.mean([iou(field[w] >= t, area[w]) for w in walls([f])])) for f in CHARRED}
                for t in np.arange(11, 21.01, 1.0)}
(ROOT / "run/posthoc.json").write_text(json.dumps(out, indent=1))

print("peaks raw/refined")
for w, p in out["peaks"].items():
    print(f"  {w:11s} {p['raw']:6.2f} {p['refined']:6.2f}")
print("rivals")
for r in rows:
    print(f"  {r['wall']:11s} mass {r['mass']:.3f}  tmpl {r['template']:.3f}  true-size {r['template_true_size']:.3f}  best other wall {r['best_other_wall']:.3f} ({r['best_other_wall_id']})")
for k in ("mass", "template", "template_true_size", "best_other_wall"):
    print("  mean", k, round(float(np.mean([r[k] for r in rows])), 3))
print("wins vs true-size", sum(r["mass"] > r["template_true_size"] for r in rows),
      "| vs best other wall", sum(r["mass"] > r["best_other_wall"] for r in rows))
for k, v in alt.items():
    print("interp", k, v["n_070"], "walls >=0.70, mean", round(v["mean"], 3))
for t, v in out["sweep"].items():
    print("t", t, "  ".join(f"{f} {x:.3f}" for f, x in v.items()))
