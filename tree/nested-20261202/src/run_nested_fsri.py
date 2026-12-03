"""Nested FSRI comparison. Writes ../result_nested_fsri.json (refuses to overwrite)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nested import *   # noqa
H = Path(__file__).resolve().parent.parent
OUT = H / "result_nested_fsri.json"
if OUT.exists(): sys.exit("exists")
mass = load_mass_dict()
R = nested_fsri(mass)
NAMES = ["loc", "img", "ref", "rawfit", "relfit", "cv", "sd", "corr", "logit", "oracle"]
res = {"per_wall": {}, "params": {}, "trust": {}, "records": {}}
for (k, O), v in R.items():
    P = v["P"]
    res["params"][f"{k}|{O}"] = dict(eps=P["eps"], raw_t=P["raw_t"], rel_t=P["rel_t"], sig={n: list(P[("sig", n)]) for n in ("loo_loc", "sd", "corr")}, prior=list(map(float, v["prior"])), kern=list(v["kern"]),
                                    n_inner=len(v["inner"]), inner_pos_gain=sum(r["loc"] - r["img"] > 0 for r in v["inner"]))
    for o in v["outer"]:
        r = o["rec"]
        res["per_wall"].setdefault(str(k), {})[r["wall"]] = {n: o["pred"][n] for n in NAMES}
        res["trust"].setdefault(str(k), {})[r["wall"]] = {n: bool(t) for n, t in o["trust"].items()}
        res["records"].setdefault(str(k), {})[r["wall"]] = {a: r[a] for a in ("flag", "loo_loc", "loo_img", "sd", "corr", "loc", "img", "loc_un", "img_un")}
OUT.write_text(json.dumps(res, default=float)); print("written")
