import sys, pickle, json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jlib import *
OUT = Path(__file__).resolve().parent.parent
res = pickle.load(open(OUT / "joint_raw.pkl", "rb"))
R = {}
def gm(vals_by_group): return float(np.mean(list(vals_by_group.values())))
def grp(k, fn):  # fn(wall_record)-> scalar ; returns {group: mean over its 3 walls}
    return {O: float(np.mean([fn(res[(k, O, w)]) for w in walls([O])])) for O in FIRES}
for k in KS:
    un = np.setdiff1d(np.arange(55), SEL[k]); k_r = {}
    for mode in ("o", "n"):
        D = grp(k, lambda r: r["correct"]["un"]["D" + mode]); E = grp(k, lambda r: r["correct"]["un"]["E" + mode]); A = grp(k, lambda r: r["correct"]["un"]["A"])
        gain = {O: D[O] - E[O] for O in FIRES}
        rel = lambda drop: (np.mean([D[O] for O in FIRES if O != drop]) - np.mean([E[O] for O in FIRES if O != drop])) / np.mean([D[O] for O in FIRES if O != drop])
        # wall-level paired
        wall = [(w, res[(k, O, w)]["correct"]["un"]["D" + mode] - res[(k, O, w)]["correct"]["un"]["E" + mode]) for O in FIRES for w in walls([O])]
        mean_gain = float(np.mean(list(gain.values())))
        k_r[mode] = dict(A=gm(A), D=gm(D), E=gm(E), gain_ED=mean_gain, rel_gain_ED=float(mean_gain / gm(D)),
                         rel_gain_EA=float((gm(A) - gm(E)) / gm(A)), rel_gain_DA=float((gm(A) - gm(D)) / gm(A)),
                         group_gain=gain, group_A=A, group_D=D, group_E=E,
                         logo_rel_gain_ED={O: float(rel(O)) for O in FIRES},
                         n_groups_helped=int(sum(v > 0 for v in gain.values())), n_groups_harmed=int(sum(v < 0 for v in gain.values())),
                         n_walls_harmed=int(sum(g < 0 for _, g in wall)), worst_wall_harm=float(min(g for _, g in wall)), best_wall_gain=float(max(g for _, g in wall)),
                         wall_gain={w: float(g) for w, g in wall},
                         E_vs_A_groups_harmed=[O for O in FIRES if E[O] > A[O]], D_vs_A_groups_harmed=[O for O in FIRES if D[O] > A[O]])
    # fitted weights + actual incremental effect (ordinary)
    wt = {}
    for O in FIRES:
        rows = [res[(k, O, w)]["correct"] for w in walls([O])]
        a = [r["coefs"]["Eo"][0] for r in rows]; b = [r["coefs"]["Eo"][1] for r in rows]
        inc = [float(np.sqrt(np.mean((r["coefs"]["Eo"][1] * r["D"][un, 1]) ** 2))) for r in rows]
        wt[O] = dict(a=float(np.mean(a)), b=float(np.mean(b)), incr_rms=float(np.mean(inc)), b_values=b)
    k_r["weights"] = wt
    # budgets-level sensitivity of Swedish later
    R[k] = k_r
json.dump(R, open(OUT / "result_primary.json", "w"), indent=1)
for k in KS:
    o = R[k]["o"]
    print(f"k={k} A {o['A']:.3f} D {o['D']:.3f} E {o['E']:.3f}  E-D {o['gain_ED']:.3f} ({100*o['rel_gain_ED']:.1f}%)  E vs A {100*o['rel_gain_EA']:.1f}%  D vs A {100*o['rel_gain_DA']:.1f}%")
    print("  group gain E-D:", {O: round(v, 2) for O, v in o["group_gain"].items()})
    print("  LOGO rel gain:", {O: round(100 * v, 1) for O, v in o["logo_rel_gain_ED"].items()})
    print("  groups helped/harmed", o["n_groups_helped"], o["n_groups_harmed"], "walls harmed", o["n_walls_harmed"], "worst", round(o["worst_wall_harm"], 2), "best", round(o["best_wall_gain"], 2))
    print("  E>A groups:", o["E_vs_A_groups_harmed"], " D>A:", o["D_vs_A_groups_harmed"])
    n = R[k]["n"]; print("  noise: E-D", round(n["gain_ED"], 3), f"{100*n['rel_gain_ED']:.1f}%", "LOGO", {O: round(100 * v, 1) for O, v in n["logo_rel_gain_ED"].items()})
    print("  weights a,b,incr:", {O: (round(v["a"], 2), round(v["b"], 2), round(v["incr_rms"], 2)) for O, v in R[k]["weights"].items()})
