import sys, pickle, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from layouts import *
from scipy.stats import spearmanr
OUT = Path(__file__).resolve().parent.parent
mass = load_mass_dict(); res = pickle.load(open(OUT / "layout_raw.pkl", "rb")); ref = json.load(open(OUT / "result_fsri.json"))
rm = lambda a: float(np.sqrt(np.mean(a ** 2)))
R = {}
for k in KS:
    R[k] = {}
    for n in "ABP":
        rows = []
        for O in FIRES:
            for w in walls([O]):
                r = res[(k, n, O, w)]; y = mass[w]; c = r["common"]; own = r["own"]
                q = (r["E"] - r["D"])[c]; e = (y - r["D"])[c]; qq = q @ q
                fs = float(np.clip(e @ q / qq, 0, 1)) if qq > 1e-12 else None
                rows.append(dict(fire=O, wall=w, gamma=r["gamma"], rms_q=rm(q), fstar=fs,
                                 **{f"{a}_c": rm((r[a] - y)[c]) for a in ("D", "E", "C")}, **{f"{a}_own": rm((r[a] - y)[own]) for a in ("D", "E", "C")},
                                 Cdon_c=float(np.mean([rm((p - y)[c]) for p in r["Cdon"]]))))
        eg = lambda key: float(np.mean([np.mean([x[key] for x in rows if x["fire"] == O]) for O in FIRES]))
        nz = [x for x in rows if x["rms_q"] >= 0.02 and x["fstar"] is not None]
        mae = float(np.mean([abs(x["gamma"] - x["fstar"]) for x in nz])) if nz else None
        sp = float(spearmanr([x["gamma"] for x in nz], [x["fstar"] for x in nz])[0]) if len(nz) > 3 else None
        diag = support_diag(res[(k, n, "BURN", "BURN_GWB_1")]["sel"])
        R[k][n] = dict(sel=[int(s) for s in res[(k, n, "BURN", "BURN_GWB_1")]["sel"]], common_n=len(res[(k, n, "BURN", "BURN_GWB_1")]["common"]), diag=diag,
                       common={a: eg(f"{a}_c") for a in ("D", "E", "C")}, own={a: eg(f"{a}_own") for a in ("D", "E", "C")}, Cdon_common=eg("Cdon_c"),
                       gamma_mae=mae, gamma_spearman=sp, n_nonnegligible=len(nz), rows=rows)
    # consistency of layout A with frozen result (own set)
    R[k]["A_vs_frozen"] = {a: abs(R[k]["A"]["own"][a] - ref[str(k)]["equal_group"][a]) for a in ("D", "E", "C")}
    for n in "ABP":
        x = R[k][n]; c = x["common"]
        print(k, n, "M %.2f" % x["diag"]["M"], "common D/E/C %.3f %.3f %.3f" % (c["D"], c["E"], c["C"]), "E-C %.4f" % (c["E"] - c["C"]), "D-C %.3f" % (c["D"] - c["C"]),
              "own D/E/C %.3f %.3f %.3f" % tuple(x["own"][a] for a in "DEC"), "MAE", None if x["gamma_mae"] is None else round(x["gamma_mae"], 3), "n", x["n_nonnegligible"], "rho", None if x["gamma_spearman"] is None else round(x["gamma_spearman"], 2), "donor-C %.3f" % (x["Cdon_common"] - c["C"]))
    print("  A vs frozen", R[k]["A_vs_frozen"])
json.dump(R, open(OUT / "result_layouts.json", "w"), indent=1)
