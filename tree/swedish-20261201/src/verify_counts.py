"""Verify two claims from the code and saved results. Writes verify_counts.json."""
import json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent.parent
src = (H / "src/sampling_eval.py").read_text().split("res = {\"slabs\"")[0].replace('OUT = H / "result_sampling.json"\nif OUT.exists(): sys.exit("result exists: scored once")\n', "")
ns = {"__file__": str(H / "src/sampling_eval.py"), "__name__": "x"}; exec(compile(src, "defs", "exec"), ns); globals().update({k: v for k, v in ns.items() if not k.startswith("__")})
out = {"swedish_selection_change": {}, "fsri_switching": {}}
for k in KS:
    for lam, tag in ((0.25, "C"), (0.05, "C05")):
        same = []; diff = []
        for n in reg:
            fs = features(n, reg[n]["corners"])[:, :2]
            (same if set(pick(k)) == set(pick(k, fs, lam)) else diff).append(n)
        out["swedish_selection_change"][f"{tag}_k{k}"] = dict(identical=same, changed=diff, n_identical=len(same), n_changed=len(diff))
w = json.loads((H.parent / "sampling-20261201/warning.json").read_text())
for k in ("5", "8", "12"):
    for label, sel in (("all21", list(w)), ("without_burner", [x for x in w if not x.startswith("BURN")])):
        loc = np.array([w[x][k]["loc"] for x in sel]); img = np.array([w[x][k]["img"] for x in sel]); fl = np.array([w[x][k]["flag"] for x in sel])
        sw = np.where(fl < 0, img, loc)
        out["fsri_switching"][f"k{k}_{label}"] = dict(n=len(sel), loc=float(loc.mean()), img=float(img.mean()), switch=float(sw.mean()), pct_lower_than_loc=float(100 * (loc.mean() - sw.mean()) / loc.mean()))
(H / "verify_counts.json").write_text(json.dumps(out, indent=1))
for k, v in out["swedish_selection_change"].items(): print(k, "identical", v["n_identical"], v["identical"], "| changed", v["n_changed"], v["changed"])
for k, v in out["fsri_switching"].items(): print(k, {a: round(b, 3) for a, b in v.items()})
