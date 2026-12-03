"""Added after seeing the maps (post hoc diagnostic): does the sampled set 'see' the image index? v = sd(h at measured pieces)/sd(h over all pieces) (operational).
Writes ../result_visibility.json (refuses to overwrite)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
H = Path(__file__).resolve().parent.parent
OUT = H / "result_visibility.json"
if OUT.exists(): sys.exit("exists")
A = np.load(H / "mech_arrays.npz"); R = json.loads((H / "result_mechanism.json").read_text())["rows"]
rng = np.random.default_rng(4)
for r in R:
    h = A[f"{r['wall']}|{r['k']}|h"]; sel = A[f"{r['wall']}|{r['k']}|sel"]
    r["vis"] = float(h[sel].std() / (h.std() + 1e-12)); r["h_sd"] = float(h.std())
def boot(a, b, f, B=2000):
    a, b, f = map(np.array, (a, b, f)); ft = sorted(set(f)); v = []
    for _ in range(B):
        p = rng.choice(ft, len(ft)); i = np.concatenate([np.where(f == x)[0] for x in p])
        if len(set(a[i])) > 1 and len(set(b[i])) > 1: v.append(spearmanr(a[i], b[i])[0])
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
S = {}
for k in (5, 8, 12):
    Q = [r for r in R if r["k"] == k]; f = [r["fire"] for r in Q]; g = lambda key: [r[key] for r in Q]
    cls = {"correct trust": [r for r in Q if r["flag"] < 0 and r["gain"] > 0], "false trust": [r for r in Q if r["flag"] < 0 and r["gain"] <= 0], "missed benefit": [r for r in Q if r["flag"] >= 0 and r["gain"] > 0], "correct rejection": [r for r in Q if r["flag"] >= 0 and r["gain"] <= 0]}
    mis = [float((r["flag"] < 0) != (r["gain"] > 0)) for r in Q]
    S[k] = dict(by_class={c: dict(n=len(v), vis=float(np.mean([r["vis"] for r in v])) if v else None, h_sd=float(np.mean([r["h_sd"] for r in v])) if v else None) for c, v in cls.items()},
                vis_vs_misleading=dict(v=float(spearmanr(g("vis"), mis)[0]), ci=boot(g("vis"), mis, f)), vis_vs_gain=dict(v=float(spearmanr(g("vis"), g("gain"))[0]), ci=boot(g("vis"), g("gain"), f)),
                abs_flag_vs_misleading=float(spearmanr([abs(x) for x in g("flag")], mis)[0]), vis_vs_abs_flag=float(spearmanr(g("vis"), [abs(x) for x in g("flag")])[0]))
OUT.write_text(json.dumps(dict(summary=S, rows=[{a: r[a] for a in ("wall", "k", "vis", "h_sd")} for r in R]), default=float))
print(json.dumps(S, indent=1))
