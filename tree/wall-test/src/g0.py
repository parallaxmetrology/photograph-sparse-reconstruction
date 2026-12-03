"""Gate G0: reproduce the five published per-fire line means. Computes no overlap."""
import itertools, json
import numpy as np
from common import *

mass = load_mass()
zf = open_damage()
lines = {w: load_mask(zf, w, "line")[0] for w in walls(CHARRED)}

res = []
for ex, rf in itertools.product(EXTRAP, REFINE):
    per_wall = {w: line_mean(refine(mass[w], ex, rf), lines[w]) for w in lines}
    fire = {f: float(np.mean([per_wall[w] for w in walls([f])])) for f in CHARRED}
    dev = max(abs(fire[f] - PUBLISHED[f]) for f in CHARRED)
    res.append(dict(extrap=ex, refine=rf, fire=fire, per_wall=per_wall, max_dev=dev,
                    overall=float(np.mean(list(fire.values())))))
    print(f"{ex:7s} {rf:7s} max dev {dev:6.3f}  overall {res[-1]['overall']:.2f}  "
          + "  ".join(f"{f} {fire[f]:.2f}" for f in CHARRED))

# 'none' leaves part of the measured region undefined, so it can only be diagnostic.
usable = [r for r in res if r["extrap"] != "none"]
best = min(usable, key=lambda r: r["max_dev"])
best_any = min(res, key=lambda r: r["max_dev"])
out = dict(published=PUBLISHED, tried=res, chosen={k: best[k] for k in ("extrap", "refine", "max_dev", "fire", "overall")},
           best_including_none=[best_any["extrap"], best_any["refine"], best_any["max_dev"]],
           passed=bool(best["max_dev"] <= 0.5))
(ROOT / "run").mkdir(exist_ok=True)
(ROOT / "run/g0.json").write_text(json.dumps(out, indent=1))
print("chosen", best["extrap"], best["refine"], "| G0", "PASS" if out["passed"] else "FAIL")
