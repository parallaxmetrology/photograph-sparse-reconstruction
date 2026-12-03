import sys, pickle, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dlib import *
OUT = Path(__file__).resolve().parent.parent
mass = load_mass_dict(); res = pickle.load(open(OUT / "fsri_raw.pkl", "rb"))
rm = lambda a: float(np.sqrt(np.mean(a ** 2)))
R = {}
for k in KS:
    un = np.setdiff1d(np.arange(55), SEL[k])
    g = {t: {} for t in ("A", "D", "E", "C", "Edon", "Cdon")}; wl = []
    for O in FIRES:
        rows = []
        for w in walls([O]):
            y = mass[w]; r = res[(k, O, w)]; c = r["correct"]
            s = lambda p: rm((p - y)[un])
            d = dict(D=s(c["D"]), E=s(c["E"]), C=s(c["pred"]), gamma=c["gamma"],
                     Edon=float(np.mean([s(v["E"]) for v in r["swap"].values()])),
                     Cdon=float(np.mean([s(v["pred"]) for v in r["swap"].values()])),
                     gdon=[v["gamma"] for v in r["swap"].values()])
            rows.append((w, d)); wl.append(dict(wall=w, fire=O, **{a: d[a] for a in ("D", "E", "C", "Edon", "Cdon", "gamma")}))
        for a in ("D", "E", "C", "Edon", "Cdon"): g[a][O] = float(np.mean([d[a] for _, d in rows]))
    m = lambda a: float(np.mean(list(g[a].values())))
    out = dict(equal_group={a: m(a) for a in ("D", "E", "C", "Edon", "Cdon")}, by_type=g, walls=wl)
    loto = lambda f: {O: float(np.mean([f(P) for P in FIRES if P != O])) for O in FIRES}
    out["loto_D_minus_C"] = loto(lambda P: g["D"][P] - g["C"][P]); out["loto_D_minus_E"] = loto(lambda P: g["D"][P] - g["E"][P])
    out["loto_Cdon_minus_C"] = loto(lambda P: g["Cdon"][P] - g["C"][P]); out["loto_Edon_minus_E"] = loto(lambda P: g["Edon"][P] - g["E"][P])
    out["gain_over_D_by_type"] = {O: {"E": g["D"][O] - g["E"][O], "C": g["D"][O] - g["C"][O]} for O in FIRES}
    out["walls_C_harmed_vs_D"] = int(sum(x["C"] > x["D"] + 1e-9 for x in wl)); out["walls_E_harmed_vs_D"] = int(sum(x["E"] > x["D"] + 1e-9 for x in wl))
    out["mean_gamma"] = float(np.mean([x["gamma"] for x in wl])); out["gamma_hist"] = dict(zero=int(sum(x["gamma"] == 0 for x in wl)), one=int(sum(x["gamma"] == 1 for x in wl)), mid=int(sum(0 < x["gamma"] < 1 for x in wl)))
    R[k] = out
    e = out["equal_group"]
    print(k, {a: round(v, 4) for a, v in e.items()}, "C vs D %.1f%% E vs D %.1f%%" % (100 * (e["D"] - e["C"]) / e["D"], 100 * (e["D"] - e["E"]) / e["D"]), "harm walls C/E", out["walls_C_harmed_vs_D"], out["walls_E_harmed_vs_D"], out["gamma_hist"])
    print("  gain over D by type", {O: (round(v["E"], 3), round(v["C"], 3)) for O, v in out["gain_over_D_by_type"].items()})
    print("  LOTO D-C", {O: round(v, 3) for O, v in out["loto_D_minus_C"].items()}, "\n  LOTO Cdon-C", {O: round(v, 3) for O, v in out["loto_Cdon_minus_C"].items()})
json.dump(R, open(OUT / "result_fsri.json", "w"), indent=1)
