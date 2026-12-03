"""Variance decomposition of the warning and the gain over random designs (same generator and seed as design_variation.py). Writes ../result_design_decomposition.json (refuses to overwrite)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
src = (Path(__file__).resolve().parent / "design_variation.py").read_text().split("res = {}")[0].replace('OUT = H / "result_design_variation.json"\nif OUT.exists(): sys.exit("exists")\n', "")
ns = {"__file__": __file__, "__name__": "x"}; exec(compile(src, "dv", "exec"), ns)
rec_sel, mass, FIRES, fit_prior, fit_kernel, walls, np_ = ns["rec_sel"], ns["mass"], ns["FIRES"], ns["fit_prior"], ns["fit_kernel"], ns["walls"], np
H = Path(__file__).resolve().parent.parent
OUT = H / "result_design_decomposition.json"
if OUT.exists(): sys.exit("exists")
rng = np.random.default_rng(21); res = {}
for k in (5, 8):
    rows = []
    for O in FIRES:
        train = [f for f in FIRES if f != O]; b = fit_prior(mass, train); lx, ly = fit_kernel(mass, train, k)
        for w in walls([O]):
            for _ in range(200):
                r = rec_sel(w, rng.choice(55, k, replace=False), b, lx, ly); r.update(wall=w, fire=O); rows.append(r)
    wl = sorted({r["wall"] for r in rows}); arr = lambda key: np.array([r[key] for r in rows]); wid = np.array([wl.index(r["wall"]) for r in rows])
    flag, gain, vis = arr("flag"), arr("loc") - arr("img"), arr("vis")
    eta = lambda v: float(sum(((v[wid == i].mean() - v.mean()) ** 2) * (wid == i).sum() for i in range(len(wl))) / ((v - v.mean()) ** 2).sum())
    mf = np.array([flag[wid == i].mean() for i in range(len(wl))]); mg = np.array([gain[wid == i].mean() for i in range(len(wl))])
    ft = np.array([wl[i][:4] for i in range(len(wl))])
    ref_trust = flag < 0; agree = np.mean(ref_trust == (gain > 0))
    # wall-level rule: trust wall if mean flag over designs < 0 vs realised wall mean gain
    res[str(k)] = dict(between_wall_share_flag=eta(flag), between_wall_share_gain=eta(gain), between_wall_share_vis=eta(vis),
                       wall_level_spearman_meanflag_vs_negmeangain=float(spearmanr(mf, -mg)[0]),
                       design_level_decision_agreement_with_sign_of_gain=float(agree), wall_level_trust_rate_vs_mean_gain=float(spearmanr([ref_trust[wid == i].mean() for i in range(len(wl))], mg)[0]),
                       pooled_spearman_flag_vs_neg_gain=float(spearmanr(flag, -gain)[0]),
                       share_designs_with_positive_gain=float((gain > 0).mean()))
OUT.write_text(json.dumps(res)); print(json.dumps(res, indent=1))
