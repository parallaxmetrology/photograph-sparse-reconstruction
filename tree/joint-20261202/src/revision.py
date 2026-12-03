import sys, pickle, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jlib import *
OUT = Path(__file__).resolve().parent.parent
res = pickle.load(open(OUT / "joint_raw.pkl", "rb")); mass = load_mass_dict()
R = {}
for k in KS:
    sel = np.array(SEL[k]); un = np.setdiff1d(np.arange(55), sel); sc = {}
    for O in FIRES:
        for w in walls([O]):
            r = res[(k, O, w)]["correct"]; y = mass[w]; ecv, dcv, D = r["ecv"], r["dcv"], r["D"]
            a = boxfit(dcv[:, [0]], ecv, np.ones(k))[0]
            den = dcv[:, 0] @ dcv[:, 0]; gam = (dcv[:, 1] @ dcv[:, 0]) / den if den > 1e-12 else 0.0
            perp_cv = dcv[:, 1] - gam * dcv[:, 0]; perp = D[:, 1] - gam * D[:, 0]
            e2 = ecv - a * dcv[:, 0]
            b = boxfit(perp_cv[:, None], e2, np.ones(k))[0]
            p = r["base"] + a * D[:, 0] + b * perp
            sc[(O, w)] = dict(rc=float(np.sqrt(np.mean((p[un] - y[un]) ** 2))), E=r["un"]["Eo"], D=r["un"]["Do"], A=r["un"]["A"], a=float(a), b=float(b), gamma=float(gam))
    grp = lambda key: {O: float(np.mean([sc[(O, w)][key] for w in walls([O])])) for O in FIRES}
    G = {key: grp(key) for key in ("rc", "E", "D", "A")}; m = {key: float(np.mean(list(v.values()))) for key, v in G.items()}
    logo_rc_D = {O: float((np.mean([G["D"][P] for P in FIRES if P != O]) - np.mean([G["rc"][P] for P in FIRES if P != O])) / np.mean([G["D"][P] for P in FIRES if P != O])) for O in FIRES}
    R[k] = dict(mean=m, groups=G, harmed_vs_D_rc=[O for O in FIRES if G["rc"][O] > G["D"][O]], harmed_vs_D_E=[O for O in FIRES if G["E"][O] > G["D"][O]],
                logo_rel_gain_RC_over_D=logo_rc_D, mean_b_rc=float(np.mean([v["b"] for v in sc.values()])), mean_b_E=float(np.mean([r["b"] for r in [] ] or [0])))
    print(k, {a: round(b, 3) for a, b in m.items()}, "harmed vs D  RC", R[k]["harmed_vs_D_rc"], " E", R[k]["harmed_vs_D_E"], " LOGO(BURN)", round(100 * logo_rc_D["BURN"], 1), " mean b RC", round(R[k]["mean_b_rc"], 2))
ok = []
for k in KS:
    m = R[k]["mean"]
    ok.append(m["rc"] <= m["E"] or (m["rc"] - m["E"] <= 0.02 and len(R[k]["harmed_vs_D_rc"]) <= len(R[k]["harmed_vs_D_E"])))
c1 = all(ok); c2 = all(len(R[k]["harmed_vs_D_rc"]) <= len(R[k]["harmed_vs_D_E"]) for k in KS); c3 = R[8]["logo_rel_gain_RC_over_D"]["BURN"] > 0
R["verdict"] = dict(c1_not_worse_than_E=bool(c1), c2_groups_harmed_not_larger=bool(c2), c3_k8_leave_burner_out_positive=bool(c3), adopted=bool(c1 and c2 and c3))
print(R["verdict"]); json.dump(R, open(OUT / "result_revision.json", "w"), indent=1)
