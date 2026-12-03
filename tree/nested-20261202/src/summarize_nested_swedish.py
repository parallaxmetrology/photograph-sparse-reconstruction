"""Summaries of result_nested_swedish.json (mix holdout). Equal-mix means main; slab-weighted reported separately. Writes ../summary_nested_swedish.json."""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent.parent
R = json.loads((H / "result_nested_swedish.json").read_text())
NAMES = ["loc", "img", "ref", "rawfit", "relfit", "cv", "sd", "corr", "logit", "oracle"]
out = {}
for k in ("4", "6", "9"):
    W = R["per_slab"][k]; rec = R["records"][k]; mixes = sorted({rec[s]["mix"] for s in W})
    pt = {n: {m: float(np.mean([W[s][n] for s in W if rec[s]["mix"] == m])) for m in mixes} for n in NAMES}
    eg = {n: float(np.mean(list(pt[n].values()))) for n in NAMES}; sw = {n: float(np.mean([W[s][n] for s in W])) for n in NAMES}
    gl = {n: {m: pt["loc"][m] - pt[n][m] for m in mixes} for n in NAMES}; gr = {n: {m: pt["ref"][m] - pt[n][m] for m in mixes} for n in NAMES}
    cnt = lambda d: dict(better=int(sum(v > 1e-9 for v in d.values())), worse=int(sum(v < -1e-9 for v in d.values())), tied=int(sum(abs(v) <= 1e-9 for v in d.values())))
    tr = R["trust"][k]; dec = {}
    for n in ("ref", "rawfit", "relfit", "cv", "sd", "corr"):
        wt = [s for s in W if tr[s][n] and rec[s]["img"] > rec[s]["loc"]]; mb = [s for s in W if not tr[s][n] and rec[s]["img"] < rec[s]["loc"]]
        dec[n] = dict(trust=int(sum(tr[s][n] for s in W)), wrong_trust=wt, wrong_trust_cost=float(np.mean([rec[s]["img"] - rec[s]["loc"] for s in wt])) if wt else 0.0, missed=mb, missed_gain=float(np.mean([rec[s]["loc"] - rec[s]["img"] for s in mb])) if mb else 0.0)
    out[k] = dict(per_mix=pt, equal_mix_mean=eg, slab_weighted_mean=sw, paired_vs_loc={n: cnt(gl[n]) for n in NAMES}, paired_vs_ref={n: cnt(gr[n]) for n in NAMES}, decisions=dec,
                  helped=[s for s in W if rec[s]["img"] < rec[s]["loc"]], thresholds={kk: {"raw_t": v["raw_t"], "rel_t": v["rel_t"], "inner_helped": v["inner_helped"], "n_inner": v["n_inner"]} for kk, v in R["params"].items() if kk.startswith(k + "|")})
(H / "summary_nested_swedish.json").write_text(json.dumps(out, indent=1, default=float))
for k, v in out.items():
    print("k", k, "helped", v["helped"]); print(" equal-mix", {n: round(x, 2) for n, x in v["equal_mix_mean"].items()}); print(" slab-wt", {n: round(x, 2) for n, x in v["slab_weighted_mean"].items()})
    print(" paired vs loc", {n: tuple(c.values()) for n, c in v["paired_vs_loc"].items() if n in ("ref", "rawfit", "relfit", "logit", "img")})
    print(" decisions", {n: (d["trust"], len(d["wrong_trust"]), len(d["missed"])) for n, d in v["decisions"].items()})
