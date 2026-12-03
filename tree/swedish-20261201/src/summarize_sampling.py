import json, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent.parent
r = json.loads((H / "result_sampling.json").read_text()); S = r["slabs"]; MIX = r["mix"]
slabs = list(S); img = [s for s in slabs if "C" in S[s]["4"]]; KS = ["4", "6", "9"]
def agg(vals):  # vals: dict slab->value ; mean within mix then across mixes
    m = {}
    for s, v in vals.items(): m.setdefault(MIX[s], []).append(v)
    pm = {k: float(np.mean(v)) for k, v in m.items()}; return float(np.mean(list(pm.values()))), pm
print("slabs", slabs, "image-guided on", img)
for metric in ("rmse", "rmse_unmeasured", "max_err"):
    print("\n==", metric, "(mean over mixes of mean over slabs; 8 registrable slabs)")
    for k in KS:
        row = {}
        for m in ("regular", "geometry", "C", "C05", "random"):
            vals = {s: (S[s][k][m] if m != "random" else S[s][k]["random"][metric]) if m == "random" else S[s][k][m][metric] for s in img}
            row[m] = round(agg(vals)[0], 2)
        print("k=%s" % k, row)
print("\n== paired differences on 8 slabs, whole-slab RMSE (other minus C; positive = C better)")
for k in KS:
    for ref in ("regular", "geometry", "random"):
        d = {s: (S[s][k][ref]["rmse"] if ref != "random" else S[s][k]["random"]["rmse"]) - S[s][k]["C"]["rmse"] for s in img}
        m, pm = agg(d); print(f"k={k} C vs {ref}: mean over mixes {m:+.2f}; slabs improved {sum(v>0 for v in d.values())}/8; mixes improved {sum(v>0 for v in pm.values())}/5 | per slab", {s: round(v, 1) for s, v in d.items()})
print("\n== same for C05 (lambda 0.05)")
for k in KS:
    for ref in ("regular", "geometry", "random"):
        d = {s: (S[s][k][ref]["rmse"] if ref != "random" else S[s][k]["random"]["rmse"]) - S[s][k]["C05"]["rmse"] for s in img}
        m, pm = agg(d); print(f"k={k} C05 vs {ref}: {m:+.2f}; slabs {sum(v>0 for v in d.values())}/8; mixes {sum(v>0 for v in pm.values())}/5")
print("\n== non-image arms on all 9 slabs (A2 included), whole-slab RMSE")
for k in KS:
    row = {m: round(agg({s: (S[s][k][m]["rmse"] if m != "random" else S[s][k]["random"]["rmse"]) for s in slabs})[0], 2) for m in ("regular", "geometry", "random")}
    d = {s: S[s][k]["random"]["rmse"] - S[s][k]["regular"]["rmse"] for s in slabs}
    print("k=%s" % k, row, "| regular beats random mean on", sum(v > 0 for v in d.values()), "/9 slabs; geometry vs regular:", {s: round(S[s][k]["regular"]["rmse"] - S[s][k]["geometry"]["rmse"], 1) for s in slabs})
print("\n== where C falls among random draws (share of 200 draws with lower RMSE), per slab")
for k in KS: print("k=%s" % k, {s: round(float(np.mean(np.array(S[s][k]["random_draws_rmse"]) < S[s][k]["C"]["rmse"])), 2) for s in img})
print("\n== orientation sensitivity: C minus regular RMSE by orientation (negative = C better), mean over slabs/mixes")
for k in KS:
    row = {}
    for tag in ("as_printed", "flip_lr", "flip_ud", "rot180"):
        d = {s: r["orient"][s][tag][k]["C"] - S[s][k]["regular"]["rmse"] for s in img}; row[tag] = round(agg(d)[0], 2)
    print("k=%s" % k, row)
print("\n== jitter sensitivity: C minus regular, mean over mixes: mean of jitter-means [and range across slabs of 5-95%]")
for k in KS:
    d = {s: r["jitter"][s][k]["C"][0] - S[s][k]["regular"]["rmse"] for s in img}; lo = {s: r["jitter"][s][k]["C"][1] - S[s][k]["regular"]["rmse"] for s in img}; hi = {s: r["jitter"][s][k]["C"][2] - S[s][k]["regular"]["rmse"] for s in img}
    print("k=%s" % k, round(agg(d)[0], 2), "5th pct mean", round(agg(lo)[0], 2), "95th pct mean", round(agg(hi)[0], 2))
print("\n== kernel scale sensitivity (mean over mixes, whole-slab RMSE; 8 slabs)")
for sc in ("0.5", "2.0"):
    for k in KS:
        row = {m: round(agg({s: r["scale"][s][sc][int(k)][m] if False else r["scale"][s][sc][k][m] for s in img})[0], 2) for m in ("regular", "geometry", "C", "random")}
        print("scale", sc, "k=%s" % k, row)
print("\n== per-slab whole RMSE at k=6: regular / geometry / C / random")
for s in slabs: print(s, MIX[s], "mean depth %.1f" % r["grid_stats"][s]["mean"], [round(S[s]["6"][m]["rmse"], 1) if m != "random" else round(S[s]["6"]["random"]["rmse"], 1) for m in ("regular", "geometry")] + [round(S[s]["6"]["C"]["rmse"], 1) if "C" in S[s]["6"] else None, round(S[s]["6"]["random"]["rmse"], 1)])
