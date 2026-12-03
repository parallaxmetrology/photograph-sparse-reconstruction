"""Mechanism diagnostics D1-D4 (FSRI). Retrospective quantities use the full fields and are labelled so; operational quantities use the photograph, coordinates and the k measurements only.
Writes ../result_mechanism.json (refuses to overwrite) and map images in ../maps/."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, ks_2samp
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nested import *   # noqa
H = Path(__file__).resolve().parent.parent
OUT = H / "result_mechanism.json"
if OUT.exists(): sys.exit("exists")
mass = load_mass_dict()
EDGE = np.array([(i in (0, 10)) or (j in (0, 4)) for i in range(11) for j in range(5)])
GRID = np.array([(i, j) for i in range(11) for j in range(5)], float)            # grid units
rng = np.random.default_rng(3)
rows = []; arrays = {}
for O in FIRES:
    for k in KS:
        outer, (b, lx, ly) = outer_records(mass, O, k, arrays=True)
        for r in outer:
            w = r["wall"]; y = mass[w]; sel = r["_sel"]; un = np.setdiff1d(np.arange(55), sel); h = r["_h"]; pl, pi = r["_pl"], r["_pi"]
            dsq = ((pl - y) ** 2 - (pi - y) ** 2)[un]                                      # >0: image prior better at that point (RETROSPECTIVE)
            dist = np.sqrt(((GRID[un][:, None, :] - GRID[sel][None, :, :]) ** 2).sum(-1)).min(1)
            outside = (h[un] < h[sel].min()) | (h[un] > h[sel].max())               # OPERATIONAL (photograph + coordinates + selection)
            ks_stat = float(ks_2samp(h[sel], h).statistic)                          # OPERATIONAL
            res_un = y[un] - pl[un]
            hc = h[un] - h[un].mean()
            # k-1 reconstruction gain (what leave-one-out mimics): evaluated on all pieces not in the k-1 set (RETROSPECTIVE)
            g_km1 = []
            for j in range(k):
                rest = np.delete(sel, j); un2 = np.setdiff1d(np.arange(55), rest)
                a = recon(rest, y[rest], lx, ly); c = recon(rest, y[rest] - h[rest], lx, ly) + h
                g_km1.append(float(np.sqrt(np.mean((a[un2] - y[un2]) ** 2)) - np.sqrt(np.mean((c[un2] - y[un2]) ** 2))))
            # first-5 subset flag inside the larger set (OPERATIONAL; only for k > 5)
            f5 = None
            if k > 5:
                first = SEL[5]; l0, l1 = [], []
                for t in first:
                    rest = np.setdiff1d(sel, [t]); l0.append((recon(rest, y[rest], lx, ly)[t] - y[t]) ** 2); l1.append(((recon(rest, y[rest] - h[rest], lx, ly) + h)[t] - y[t]) ** 2)
                f5 = float(np.sqrt(np.mean(l1)) - np.sqrt(np.mean(l0)))
            rows.append(dict(wall=w, fire=O, k=k, flag=r["flag"], loo_loc=r["loo_loc"], loo_img=r["loo_img"], loc=r["loc"], img=r["img"], loc_un=r["loc_un"], img_un=r["img_un"],
                             gain=r["loc"] - r["img"], gain_un=r["loc_un"] - r["img_un"], gain_km1=float(np.mean(g_km1)), flag_first5=f5,
                             outside_share=float(outside.mean()), ks=ks_stat, mean_dist=float(dist.mean()), edge_share_un=float(EDGE[un].mean()),
                             corr_h_pl=float(np.corrcoef(h[un], pl[un])[0, 1]) if pl[un].std() > 0 else 0.0,
                             corr_h_res=float(np.corrcoef(h[un], res_un)[0, 1]) if res_un.std() > 0 else 0.0,
                             slope_res_on_h=float(np.polyfit(hc, res_un, 1)[0]) if hc.std() > 0 else 0.0,
                             # point-level aggregates (RETROSPECTIVE)
                             d_edge=float(dsq[EDGE[un]].sum()), d_int=float(dsq[~EDGE[un]].sum()), d_out=float(dsq[outside].sum()), d_in=float(dsq[~outside].sum()),
                             d_far=float(dsq[dist > np.median(dist)].sum()), d_near=float(dsq[dist <= np.median(dist)].sum()), n_un=int(len(un)),
                             y_h_slope=float(np.polyfit(h - h.mean(), y - y.mean(), 1)[0]) if h.std() > 0 else 0.0))
            arrays[(w, k)] = dict(y=y, pl=pl, pi=pi, h=h, sel=sel)
# ---- summaries
def boot_spear(a, b, fires, B=2000):
    a, b, fires = np.array(a), np.array(b), np.array(fires); ft = sorted(set(fires)); vals = []
    for _ in range(B):
        pick = rng.choice(ft, len(ft)); idx = np.concatenate([np.where(fires == f)[0] for f in pick])
        if len(set(a[idx])) > 1 and len(set(b[idx])) > 1: vals.append(spearmanr(a[idx], b[idx])[0])
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]
S = {"D1": {}, "D2": {}, "D3": {}, "D4": {}}
for k in KS:
    R = [r for r in rows if r["k"] == k]; f = [r["fire"] for r in R]
    g = lambda key: [r[key] for r in R]
    d1 = {}
    for nm, a, b in (("loc: LOO RMSE vs unmeasured RMSE", g("loo_loc"), g("loc_un")), ("image: LOO RMSE vs unmeasured RMSE", g("loo_img"), g("img_un")),
                     ("flag vs -(unmeasured gain of image)", g("flag"), [-x for x in g("gain_un")]), ("flag vs -(all-piece gain)", g("flag"), [-x for x in g("gain")])):
        d1[nm] = dict(spearman=float(spearmanr(a, b)[0]), ci_block_boot_over_fire_types=boot_spear(a, b, f))
    d1["median ratio unmeasured RMSE / LOO RMSE (loc, img)"] = [float(np.median([r["loc_un"] / r["loo_loc"] for r in R])), float(np.median([r["img_un"] / r["loo_img"] for r in R]))]
    S["D1"][k] = d1
    # classes (retrospective labels)
    cls = {"correct trust": [r for r in R if r["flag"] < 0 and r["gain"] > 0], "false trust": [r for r in R if r["flag"] < 0 and r["gain"] <= 0],
           "missed benefit": [r for r in R if r["flag"] >= 0 and r["gain"] > 0], "correct rejection": [r for r in R if r["flag"] >= 0 and r["gain"] <= 0]}
    S["D2"][k] = {c: dict(n=len(v), outside_share=float(np.mean([r["outside_share"] for r in v])) if v else None, ks=float(np.mean([r["ks"] for r in v])) if v else None,
                          mean_dist=float(np.mean([r["mean_dist"] for r in v])) if v else None, edge_share_un=float(np.mean([r["edge_share_un"] for r in v])) if v else None,
                          gain=float(np.mean([r["gain"] for r in v])) if v else None) for c, v in cls.items()}
    mis = [float((r["flag"] < 0) != (r["gain"] > 0)) for r in R]
    S["D2"][k]["spearman_outside_share_vs_misleading"] = dict(v=float(spearmanr(g("outside_share"), mis)[0]), ci=boot_spear(g("outside_share"), mis, f))
    S["D2"][k]["spearman_ks_vs_misleading"] = dict(v=float(spearmanr(g("ks"), mis)[0]), ci=boot_spear(g("ks"), mis, f))
    S["D2"][k]["spearman_outside_share_vs_gain"] = dict(v=float(spearmanr(g("outside_share"), g("gain"))[0]), ci=boot_spear(g("outside_share"), g("gain"), f))
    # where the image gain/loss is concentrated (retrospective sums of squared-error differences)
    tot = lambda key: float(np.sum(g(key)))
    S["D2"][k]["point_gain_sums"] = dict(edge=tot("d_edge"), interior=tot("d_int"), outside_range=tot("d_out"), inside_range=tot("d_in"), far=tot("d_far"), near=tot("d_near"))
    # D3 shared vs additional structure by outcome class
    S["D3"][k] = {c: dict(n=len(v), corr_h_pl=float(np.mean([r["corr_h_pl"] for r in v])) if v else None, corr_h_res=float(np.mean([r["corr_h_res"] for r in v])) if v else None,
                          slope_res_on_h=float(np.mean([r["slope_res_on_h"] for r in v])) if v else None) for c, v in cls.items()}
    S["D3"][k]["spearman_gain_vs_corr_h_res"] = float(spearmanr(g("gain"), g("corr_h_res"))[0]); S["D3"][k]["spearman_gain_vs_corr_h_pl"] = float(spearmanr(g("gain"), g("corr_h_pl"))[0])
    # D4
    S["D4"][k] = dict(spearman_flag_vs_negative_gain_k=float(spearmanr(g("flag"), [-x for x in g("gain")])[0]), spearman_flag_vs_negative_gain_km1=float(spearmanr(g("flag"), [-x for x in g("gain_km1")])[0]),
                      mean_gain_k=float(np.mean(g("gain"))), mean_gain_km1=float(np.mean(g("gain_km1"))), mean_abs_gain_k=float(np.mean(np.abs(g("gain")))), mean_abs_gain_km1=float(np.mean(np.abs(g("gain_km1")))))
    if k > 5:
        S["D4"][k]["flag_first5_in_larger_set_vs_k5_gain"] = None
base5 = {r["wall"]: r for r in rows if r["k"] == 5}
for k in (8, 12):
    R = [r for r in rows if r["k"] == k]
    S["D4"][k]["flag_first5_vs_negative_gain_k"] = float(spearmanr([r["flag_first5"] for r in R], [-r["gain"] for r in R])[0])
    S["D4"][k]["flag_first5_vs_negative_gain_at_5"] = float(spearmanr([r["flag_first5"] for r in R], [-base5[r["wall"]]["gain"] for r in R])[0])
    S["D4"][k]["flag_k_vs_negative_gain_at_5"] = float(spearmanr([r["flag"] for r in R], [-base5[r["wall"]]["gain"] for r in R])[0])
    S["D4"][k]["flag_5_vs_negative_gain_at_k"] = float(spearmanr([base5[r["wall"]]["flag"] for r in R], [-r["gain"] for r in R])[0])
    S["D4"][k]["sign_agreement_flag_first5_with_flag_k"] = float(np.mean([(r["flag_first5"] < 0) == (r["flag"] < 0) for r in R]))
S["D3"]["slope_y_on_h_by_type"] = {f: float(np.mean([r["y_h_slope"] for r in rows if r["fire"] == f and r["k"] == 5])) for f in FIRES}
OUT.write_text(json.dumps(dict(summary=S, rows=rows), default=float))
np.savez(H / "mech_arrays.npz", **{f"{w}|{k}|{n}": v for (w, k), d in arrays.items() for n, v in d.items()})
print(json.dumps(S, default=float, indent=1)[:9000])
