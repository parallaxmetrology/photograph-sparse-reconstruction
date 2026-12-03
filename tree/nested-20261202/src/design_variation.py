"""Within-wall test of the visibility mechanism (exploratory; same walls, priors from the nested outer fits, random sampling designs).
For each wall and budget k in {5, 8}: 200 random k-piece designs; flag, visibility v and realised gain per design. Writes ../result_design_variation.json (refuses to overwrite)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nested import *   # noqa
H = Path(__file__).resolve().parent.parent
OUT = H / "result_design_variation.json"
if OUT.exists(): sys.exit("exists")
RV = json.loads((H / "result_revisions.json").read_text())["fsri_walls"]
mass = load_mass_dict(); rng = np.random.default_rng(21)


def rec_sel(w, sel, b, lx, ly):
    y = mass[w]; h = index_h(w, b); sel = np.array(sel); k = len(sel); ym = y[sel]
    pl = recon(sel, ym, lx, ly); pi = recon(sel, ym - h[sel], lx, ly) + h; pi[sel] = ym
    ll, li = [], []
    for j in range(k):
        rest = np.delete(sel, j); t = sel[j]
        ll.append((recon(rest, y[rest], lx, ly)[t] - y[t]) ** 2); li.append(((recon(rest, y[rest] - h[rest], lx, ly) + h)[t] - y[t]) ** 2)
    return dict(flag=float(np.sqrt(np.mean(li)) - np.sqrt(np.mean(ll))), vis=float(h[sel].std() / (h.std() + 1e-12)),
                loc=float(np.sqrt(np.mean((pl - y) ** 2))), img=float(np.sqrt(np.mean((pi - y) ** 2))))


res = {}
for k in (5, 8):
    tau = {f: next(iter(v for w, v in RV[str(k)].items() if w.startswith(f)))["t_or"] for f in FIRES}
    rows = []
    for O in FIRES:
        train = [f for f in FIRES if f != O]; b = fit_prior(mass, train); lx, ly = fit_kernel(mass, train, k)
        for w in walls([O]):
            for _ in range(200):
                r = rec_sel(w, rng.choice(55, k, replace=False), b, lx, ly); r.update(wall=w, fire=O); rows.append(r)
    out = {}
    wl = sorted({r["wall"] for r in rows})
    wsp = {}
    for w in wl:
        q = [r for r in rows if r["wall"] == w]; g = [r["loc"] - r["img"] for r in q]
        wsp[w] = dict(flag_vs_negative_gain=float(spearmanr([r["flag"] for r in q], [-x for x in g])[0]), vis_vs_gain=float(spearmanr([r["vis"] for r in q], g)[0]), mean_gain=float(np.mean(g)), sd_gain=float(np.std(g)))
    out["within_wall"] = wsp
    out["mean_within_wall_spearman"] = dict(flag=float(np.mean([v["flag_vs_negative_gain"] for v in wsp.values()])), vis=float(np.mean([v["vis_vs_gain"] for v in wsp.values()])))
    out["by_type_within_wall_spearman"] = {f: dict(flag=float(np.mean([v["flag_vs_negative_gain"] for w, v in wsp.items() if w.startswith(f)])), vis=float(np.mean([v["vis_vs_gain"] for w, v in wsp.items() if w.startswith(f)]))) for f in FIRES}
    # decisions per design, equal-group means (type means of wall means)
    def err(rule):
        per = {}
        for f in FIRES:
            vals = []
            for w in [x for x in wl if x.startswith(f)]:
                q = [r for r in rows if r["wall"] == w]
                vals.append(np.mean([(r["img"] if rule(r, f) else r["loc"]) for r in q]))
            per[f] = float(np.mean(vals))
        return per
    rules = {"loc": lambda r, f: False, "img": lambda r, f: True, "ref": lambda r, f: r["flag"] < 0, "RV": lambda r, f: r["flag"] < 0 or r["vis"] < tau[f], "oracle_per_design": None}
    per = {n: err(fn) for n, fn in rules.items() if fn is not None}
    per["oracle_per_design"] = {f: float(np.mean([min(r["loc"], r["img"]) for r in rows if r["fire"] == f])) for f in FIRES}
    out["per_type"] = per; out["equal_group"] = {n: float(np.mean(list(v.values()))) for n, v in per.items()}
    out["paired_vs_loc"] = {n: dict(better=int(sum(per["loc"][f] - per[n][f] > 1e-9 for f in FIRES)), worse=int(sum(per["loc"][f] - per[n][f] < -1e-9 for f in FIRES))) for n in ("img", "ref", "RV")}
    res[str(k)] = out
OUT.write_text(json.dumps(res, default=float))
for k, o in res.items():
    print(k, "within-wall mean Spearman", o["mean_within_wall_spearman"], "\n  by type", {f: tuple(round(x, 2) for x in v.values()) for f, v in o["by_type_within_wall_spearman"].items()}, "\n  equal-group", {n: round(v, 3) for n, v in o["equal_group"].items()}, o["paired_vs_loc"])
E=1
