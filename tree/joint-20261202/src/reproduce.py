import sys, pickle, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jlib import *
OUT = Path(__file__).resolve().parent.parent
res = pickle.load(open(OUT / "joint_raw.pkl", "rb"))
cod = json.loads(Path("/Users/russellparrish/Documents/Ztoy/output/warning-mechanism-20261202/joint_results.json").read_text())
base = json.loads(Path("/Users/russellparrish/Documents/Ztoy/output/warning-mechanism-20261202/original_folds.json").read_text())["folds"]
d = {"rmse_maxdiff": 0, "coef_maxdiff": 0, "kernel_mismatch": 0, "n": 0}
for k in KS:
    for row in cod[str(k)]["actual"]["rows"]:
        w = row["wall"]; O = row["fire"]; r = res[(k, O, w)]["correct"]
        for mode, tag in (("ordinary", "o"), ("noise", "n")):
            d["rmse_maxdiff"] = max(d["rmse_maxdiff"], abs(row[mode + "_joint"] - r["all"]["E" + tag]), abs(row[mode + "_template"] - r["all"]["D" + tag]))
            d["coef_maxdiff"] = max(d["coef_maxdiff"], float(np.max(np.abs(np.array(row[mode + "_alphas"]) - r["coefs"]["E" + tag]))))
        d["rmse_maxdiff"] = max(d["rmse_maxdiff"], abs(row["loc"] - r["all"]["A"]))
        d["kernel_mismatch"] += (base[O][str(k)]["lx"], base[O][str(k)]["ly"]) != res[(k, O, w)]["kern"]
        d["n"] += 1
print(d)
json.dump(d, open(OUT / "reproduction_check.json", "w"), indent=1)
