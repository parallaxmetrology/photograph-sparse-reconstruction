"""Paired-example maps from mech_arrays.npz (retrospective: uses full fields; marks measured pieces). Writes ../maps/*.png."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = Path(__file__).resolve().parent.parent; (H / "maps").mkdir(exist_ok=True)
A = np.load(H / "mech_arrays.npz"); R = json.loads((H / "result_mechanism.json").read_text())["rows"]
get = lambda w, k, n: A[f"{w}|{k}|{n}"]
cases = {"correct_trust_k5": [("CRIB_GWB_2", 5), ("CRIF_GWB_1", 5)], "missed_benefit_k5": [("CRIB_GWB_3", 5), ("BURN_GWB_3", 5)], "false_trust_k8": [("CRIF_GWB_3", 8), ("CRIF_GWB_2", 8)]}
row = {(r["wall"], r["k"]): r for r in R}
for name, lst in cases.items():
    fig, ax = plt.subplots(len(lst), 4, figsize=(9.2, 3.6 * len(lst) / 1.0), squeeze=False)
    for i, (w, k) in enumerate(lst):
        y, pl, pi, h, sel = (get(w, k, n) for n in ("y", "pl", "pi", "h", "sel")); r = row[(w, k)]
        e = max(np.abs(pl - y).max(), np.abs(pi - y).max())
        panels = [("measured mass loss (%)", y, "viridis", None), ("image index h", h, "viridis", None), (f"location-only error (RMSE {r['loc']:.2f})", pl - y, "RdBu_r", (-e, e)), (f"image-assisted error (RMSE {r['img']:.2f})", pi - y, "RdBu_r", (-e, e))]
        for j, (t, v, cm, lim) in enumerate(panels):
            a = ax[i, j]; im = a.imshow(v.reshape(11, 5), origin="lower", cmap=cm, vmin=None if lim is None else lim[0], vmax=None if lim is None else lim[1], aspect=0.8)
            a.scatter(sel % 5, sel // 5, s=34, facecolors="none", edgecolors="k", linewidths=1.2); a.set_xticks([]); a.set_yticks([]); a.set_title(t, fontsize=7.5)
        ax[i, 0].set_ylabel(f"{w}\nk={k}, flag {r['flag']:+.2f}\ngain {r['gain']:+.2f}", fontsize=7.5)
    fig.tight_layout(); fig.savefig(H / "maps" / f"{name}.png", dpi=110); plt.close(fig)
print("ok", [p.name for p in (H / "maps").iterdir()])
