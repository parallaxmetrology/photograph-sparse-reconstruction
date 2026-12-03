"""Summaries of result.json per ANALYSIS_PLAN.md. Writes summary.json and prints tables."""
import json, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent.parent
r = json.loads((H / "result.json").read_text())
W = r["walls"]; KS = ["5", "8", "12"]; FIRES = ["BURN", "CRIB", "CRIF", "GASB", "HEPT", "GASA", "UPCH"]
walls = list(W)
def val(w, k, m):
    x = W[w][k]
    return x["R"]["rmse_mean"] if m == "R" else x[m]["rmse"]
out = {}
print("mean whole-wall RMSE (mass-loss points), 21 walls; sd of mass over a wall averages %.2f" % np.mean([W[w]["5"]["sd_mass"] for w in walls]))
for k in KS:
    print("k=%s" % k, {m: round(float(np.mean([val(w, k, m) for w in walls])), 3) for m in ["S", "F", "T", "C", "R", "ORACLE"]},
          "| with image-assisted recon:", {m: round(float(np.mean([W[w][k][m]["rmse_img"] if m != "R" else W[w][k]["R"]["rmse_img_mean"] for w in walls])), 3) for m in ["S", "T", "C", "R"]})
print("\npaired gain over S (S minus method, + better), mean over fire types [walls improved of 21]; and vs random mean")
for k in KS:
    for m in ["F", "T", "C"]:
        per = {f: float(np.mean([val(w, k, "S") - val(w, k, m) for w in walls if w[:4] == f])) for f in FIRES}
        pr = {f: float(np.mean([val(w, k, "R") - val(w, k, m) for w in walls if w[:4] == f])) for f in FIRES}
        nwall = sum(val(w, k, "S") - val(w, k, m) > 0 for w in walls)
        print(f"k={k} {m}: mean gain vs S {np.mean(list(per.values())):+.3f} (fire types positive {sum(v>0 for v in per.values())}/7, walls {nwall}/21) | vs random mean {np.mean(list(pr.values())):+.3f} (types positive {sum(v>0 for v in pr.values())}/7) | per type", {f: round(v, 2) for f, v in per.items()})
    perS = {f: float(np.mean([val(w, k, "R") - val(w, k, "S") for w in walls if w[:4] == f])) for f in FIRES}
    print(f"k={k} S vs random mean: {np.mean(list(perS.values())):+.3f}, types positive {sum(v>0 for v in perS.values())}/7")
print("\nwhere deterministic methods fall among random draws (share of draws with lower RMSE; 0 = better than all), mean over walls")
for k in KS:
    row = {}
    for m in ["S", "F", "T", "C"]:
        row[m] = round(float(np.mean([np.mean(np.array(W[w][k]["R"]["draws"]) < W[w][k][m]["rmse"]) for w in walls])), 3)
    print("k=%s" % k, row)
print("\nimage-assisted reconstruction minus location-only (negative = image helps), mean over walls")
for k in KS:
    print("k=%s" % k, {m: round(float(np.mean([(W[w][k][m]["rmse_img"] if m != "R" else W[w][k]["R"]["rmse_img_mean"]) - val(w, k, m) for w in walls])), 3) for m in ["S", "T", "C", "R"]})
print("\ncommon-unmeasured RMSE (S vs rule), mean over walls")
for k in KS:
    for m in ["F", "T", "C"]:
        a = [W[w][k][m]["common_unmeasured"] for w in walls]
        print(f"k={k} {m}: S {np.mean([x['rmse_S'] for x in a]):.3f} rule {np.mean([x['rmse_m'] for x in a]):.3f} (n common ~{np.mean([x['n'] for x in a]):.0f})")
print("\nchosen hyperparameters per fold (k=8):", {f: (r['folds'][f]['8']['lx'], r['folds'][f]['8']['ly'], r['folds'][f]['8']['w'], r['folds'][f]['8']['lam']) for f in FIRES})
