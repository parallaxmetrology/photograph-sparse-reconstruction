import sys, pickle, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jlib import *
OUT = Path(__file__).resolve().parent.parent
res = pickle.load(open(OUT / "joint_raw.pkl", "rb")); mass = load_mass_dict()
R = {}
bound = (XY[:, 0] == XY[:, 0].min()) | (XY[:, 0] == XY[:, 0].max()) | (XY[:, 1] == XY[:, 1].min()) | (XY[:, 1] == XY[:, 1].max())
for k in KS:
    sel = np.array(SEL[k]); un = np.setdiff1d(np.arange(55), sel); rows = []
    for O in FIRES:
        ws = walls([O]); b, lx, ly, T = outer_ctx(mass, O, k)
        # type-level photographic correction = mean over repeats of (h - W h_S)
        dh_all = [res[(k, O, w)]["correct"]["D"][:, 1] for w in ws]; dh_type = np.mean(dh_all, axis=0)
        for i, w in enumerate(ws):
            r = res[(k, O, w)]["correct"]; y = mass[w]
            e = y - r["base"] if False else None
            dT, dh = r["D"][un, 0], r["D"][un, 1]
            dcv = r["dcv"]; ecv = r["ecv"]
            # 1 collinearity
            corr_all = float(np.corrcoef(dT, dh)[0, 1]) if dT.std() > 0 and dh.std() > 0 else 0.0
            corr_cv = float(np.corrcoef(dcv[:, 0], dcv[:, 1])[0, 1]) if dcv[:, 0].std() > 0 and dcv[:, 1].std() > 0 else 0.0
            cond = float(np.linalg.cond(dcv)) if np.linalg.matrix_rank(dcv) == 2 else float("inf")
            # 2/3 support-point dependence: refit (a,b) dropping each measured point
            full = r["coefs"]["Eo"]; shifts = []
            for j in range(k):
                keep = np.delete(np.arange(k), j)
                try: c = boxfit(dcv[keep], ecv[keep], np.ones(k - 1))
                except Exception: c = full
                shifts.append(abs(c[1] - full[1]))
            # 4 type-level vs wall-specific: share of this wall's b*dh (unmeasured) captured by the type-mean correction
            own = dh; typ = dh_type[un]
            spec = own - typ  # wall-specific departure from the type mean correction
            share_typ = float(np.sum(typ ** 2) / max(np.sum(own ** 2), 1e-12))
            # retrospective: does the realised residual after template (y - base - a dT) correlate with dh? and with type-mean dh vs specific dh
            res_after_T = (y - (r["base"] + r["D"] @ np.array([r["coefs"]["Do"][0], 0])))[un]
            c_own = float(np.corrcoef(res_after_T, own)[0, 1]) if own.std() > 0 and res_after_T.std() > 0 else 0.0
            c_typ = float(np.corrcoef(res_after_T, typ)[0, 1]) if typ.std() > 0 and res_after_T.std() > 0 else 0.0
            c_spec = float(np.corrcoef(res_after_T, spec)[0, 1]) if spec.std() > 0 and res_after_T.std() > 0 else 0.0
            wn = np.mean(r["wn"]); frac_bound = float(bound[sel].mean())
            rows.append(dict(wall=w, fire=O, corr_all=corr_all, corr_cv=corr_cv, cond=cond, b=float(full[1]), a=float(full[0]),
                             max_b_shift=float(max(shifts)), mean_b_shift=float(np.mean(shifts)), share_typ=share_typ,
                             c_own=c_own, c_typ=c_typ, c_spec=c_spec, wn=float(wn),
                             gain_ED=float(r["un"]["Do"] - r["un"]["Eo"]), gain_swap=float(np.mean([v["un"]["Eo"] for v in res[(k, O, w)]["swap"].values()]) - r["un"]["Eo"])))
    R[k] = rows
    f = lambda key: np.array([x[key] for x in rows])
    fin = np.isfinite(f("cond"))
    print(f"k={k}: |corr(dT,dh)| unmeasured median {np.median(np.abs(f('corr_all'))):.2f}  LOO-points median |corr| {np.median(np.abs(f('corr_cv'))):.2f}  cond median {np.median(f('cond')[fin]):.1f}")
    print(f"   b shift on dropping one support point: median max {np.median(f('max_b_shift')):.2f}  walls with max shift>0.25: {int((f('max_b_shift')>0.25).sum())}/21")
    print(f"   share of own correction power in type-mean correction: median {np.median(f('share_typ')):.2f}")
    print(f"   retrospective corr of post-template residual with: own dh {np.mean(f('c_own')):.2f}, type-mean dh {np.mean(f('c_typ')):.2f}, wall-specific part {np.mean(f('c_spec')):.2f}")
    print(f"   walls b>0.05: {int((f('b')>0.05).sum())}; of those with gain_ED<0: {int(((f('b')>0.05)&(f('gain_ED')<0)).sum())}")
json.dump(R, open(OUT / "result_mechanism.json", "w"), indent=1)
