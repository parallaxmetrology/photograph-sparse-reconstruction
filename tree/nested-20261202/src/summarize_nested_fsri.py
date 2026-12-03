"""Summaries of result_nested_fsri.json: equal-group means, paired group differences, decisions. Writes ../summary_nested_fsri.json."""
import json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent.parent
R = json.loads((H / "result_nested_fsri.json").read_text())
orig = json.loads((H.parent / "reliability-20261202/result_diagnostics.json").read_text())["fsri"]
FIRES = ["BURN", "CRIB", "CRIF", "GASB", "HEPT", "GASA", "UPCH"]
NAMES = ["loc", "img", "ref", "rawfit", "relfit", "cv", "sd", "corr", "logit", "oracle"]
out = {}
for k in ("5", "8", "12"):
    W = R["per_wall"][k]; rec = R["records"][k]
    pt = {n: {f: float(np.mean([W[w][n] for w in W if w.startswith(f)])) for f in FIRES} for n in NAMES}
    eg = {n: float(np.mean(list(pt[n].values()))) for n in NAMES}
    sw = {n: float(np.mean([W[w][n] for w in W])) for n in NAMES}
    # paired group-level differences (positive = comparator better = lower error)
    pg_loc = {n: {f: pt["loc"][f] - pt[n][f] for f in FIRES} for n in NAMES}
    pg_ref = {n: {f: pt["ref"][f] - pt[n][f] for f in FIRES} for n in NAMES}
    cnt = lambda d: dict(better=int(sum(v > 1e-9 for v in d.values())), worse=int(sum(v < -1e-9 for v in d.values())), tied=int(sum(abs(v) <= 1e-9 for v in d.values())))
    # check: outer reference/location/image equal the original diagnostics (original ref used prior/kernel without own type = same fit)
    chk = max(abs(W[w]["ref"] - orig[k]["per_wall"][w]["ref"]) for w in W), max(abs(W[w]["loc"] - orig[k]["per_wall"][w]["loc"]) for w in W)
    # decisions: wrong trust / missed benefit for each rule
    dec = {}
    for n in ("ref", "rawfit", "relfit", "cv", "sd", "corr"):
        tr = R["trust"][k]; wt = [w for w in W if tr[w][n] and rec[w]["img"] > rec[w]["loc"]]; mb = [w for w in W if not tr[w][n] and rec[w]["img"] < rec[w]["loc"]]
        dec[n] = dict(trust=int(sum(tr[w][n] for w in W)), wrong_trust=len(wt), wrong_trust_cost=float(np.mean([rec[w]["img"] - rec[w]["loc"] for w in wt])) if wt else 0.0,
                      missed=len(mb), missed_gain=float(np.mean([rec[w]["loc"] - rec[w]["img"] for w in mb])) if mb else 0.0)
    out[k] = dict(per_type=pt, equal_group_mean=eg, surface_weighted_mean=sw, paired_vs_loc={n: cnt(pg_loc[n]) for n in NAMES}, paired_vs_ref={n: cnt(pg_ref[n]) for n in NAMES},
                  group_diff_vs_loc=pg_loc, group_diff_vs_ref=pg_ref, decisions=dec, check_ref_loc_vs_original=chk,
                  thresholds={key: {"raw_t": v["raw_t"], "rel_t": v["rel_t"]} for key, v in R["params"].items() if key.startswith(k + "|")})
(H / "summary_nested_fsri.json").write_text(json.dumps(out, default=float, indent=1))
for k, v in out.items():
    print("k", k, "check", v["check_ref_loc_vs_original"])
    print(" equal-group", {n: round(x, 3) for n, x in v["equal_group_mean"].items()})
    print(" paired vs loc (better/worse/tied)", {n: tuple(c.values()) for n, c in v["paired_vs_loc"].items()})
    print(" paired vs ref", {n: tuple(c.values()) for n, c in v["paired_vs_ref"].items() if n not in ("ref",)})
    print(" decisions", {n: (d["trust"], d["wrong_trust"], round(d["wrong_trust_cost"], 2), d["missed"], round(d["missed_gain"], 2)) for n, d in v["decisions"].items()})
