import sys, pickle, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jlib import *
OUT = Path(__file__).resolve().parent.parent
res = pickle.load(open(OUT / "joint_raw.pkl", "rb"))
R = {}
for k in KS:
    def wallscore(r, tag, arm="Eo"):
        if tag == "swap": return float(np.mean([v["un"][arm] for v in r["swap"].values()]))
        return r[tag]["un"][arm]
    tags = ["correct", "swap", "lr", "ud", "rot"]
    g = {t: {O: float(np.mean([wallscore(res[(k, O, w)], t) for w in walls([O])])) for O in FIRES} for t in tags}
    gD = {O: float(np.mean([res[(k, O, w)]["correct"]["un"]["Do"] for w in walls([O])])) for O in FIRES}
    gA = {O: float(np.mean([res[(k, O, w)]["correct"]["un"]["A"] for w in walls([O])])) for O in FIRES}
    out = dict(equal_group={t: float(np.mean(list(g[t].values()))) for t in tags}, D=float(np.mean(list(gD.values()))), A=float(np.mean(list(gA.values()))), groups=g, group_D=gD)
    # paired correct vs swap per group (positive = correct better); LOGO of equal-group difference
    diff = {t: {O: g[t][O] - g["correct"][O] for O in FIRES} for t in tags[1:]}
    out["swap_minus_correct_by_group"] = diff["swap"]
    out["logo_swap_minus_correct"] = {O: float(np.mean([diff["swap"][P] for P in FIRES if P != O])) for O in FIRES}
    out["groups_correct_better_than_swap"] = int(sum(v > 0 for v in diff["swap"].values()))
    out["groups_correct_better_than_all_flips"] = int(sum(all(diff[t][O] > 0 for t in ("lr", "ud", "rot")) for O in FIRES))
    # wall-level: correct vs swap
    wl = []
    for O in FIRES:
        for w in walls([O]):
            r = res[(k, O, w)]; wl.append(wallscore(r, "swap") - r["correct"]["un"]["Eo"])
    out["wall_swap_minus_correct"] = dict(mean=float(np.mean(wl)), n_correct_better=int(sum(x > 0 for x in wl)), n=len(wl))
    # swap versus template-only (is swapped photo still better than template?)
    out["swap_minus_D_equal_group"] = float(np.mean(list(g["swap"].values())) - out["D"])
    # swap fitted weight
    out["mean_b_correct"] = float(np.mean([res[(k, O, w)]["correct"]["coefs"]["Eo"][1] for O in FIRES for w in walls([O])]))
    out["mean_b_swap"] = float(np.mean([v["coefs"]["Eo"][1] for O in FIRES for w in walls([O]) for v in res[(k, O, w)]["swap"].values()]))
    R[k] = out
    print(f"k={k}  A {out['A']:.3f}  D {out['D']:.3f}  E correct {out['equal_group']['correct']:.3f}  swap {out['equal_group']['swap']:.3f}  LR {out['equal_group']['lr']:.3f} UD {out['equal_group']['ud']:.3f} ROT {out['equal_group']['rot']:.3f}")
    print("   swap-correct by group:", {O: round(v, 2) for O, v in diff["swap"].items()}, " LOGO:", {O: round(v, 3) for O, v in out["logo_swap_minus_correct"].items()})
    print("   groups correct>swap", out["groups_correct_better_than_swap"], " walls", out["wall_swap_minus_correct"], " swap-D", round(out["swap_minus_D_equal_group"], 3), " b correct/swap", round(out["mean_b_correct"], 2), round(out["mean_b_swap"], 2))
json.dump(R, open(OUT / "result_controls.json", "w"), indent=1)
