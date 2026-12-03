"""Nested, mix-holdout evaluation on the eight registrable Swedish slabs (replaces the inline R-LOMO). Mix holdout is NOT independent-fire validation.
Writes ../result_nested_swedish.json and ../leak_check_swedish.json (refuse to overwrite)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import fit_comparators, predict_all, trust_of, group_mean     # noqa
H = Path(__file__).resolve().parent.parent; ROOT = H.parent
SH = ROOT / "swedish-20261201"
src = (SH / "src/sampling_eval.py").read_text().split("res = {\"slabs\"")[0].replace('OUT = H / "result_sampling.json"\nif OUT.exists(): sys.exit("result exists: scored once")\n', "").replace("H = Path(__file__).resolve().parent.parent", f"H = Path('{SH}')")
ns = {"__file__": str(SH / "src/sampling_eval.py"), "__name__": "x"}; exec(compile(src, "swe", "exec"), ns)
recon, pick, GR, MIX, features, reg = ns["recon"], ns["pick"], ns["grids"], ns["MIX"], ns["features"], ns["reg"]
FEAT = {n: features(n, reg[n]["corners"])[:, :2] for n in reg}
SLABS = sorted(FEAT); MIXES = sorted({MIX[s] for s in SLABS}); KS = [4, 6, 9]


def fit_prior(grids, groups):
    tr = [s for s in SLABS if MIX[s] in groups]
    return np.linalg.lstsq(np.vstack([FEAT[s] for s in tr]), np.concatenate([grids[s].ravel() - grids[s].mean() for s in tr]), rcond=None)[0]


def record(s, k, grids, b):
    y = grids[s].ravel(); h = FEAT[s] @ b; sel = np.array(pick(k)); un = np.setdiff1d(np.arange(42), sel); ym = y[sel]
    pl = recon(sel, ym); pi = recon(sel, ym - h[sel]) + h; pi[sel] = ym; ll, li = [], []
    for j in range(k):
        rest = np.delete(sel, j); t = sel[j]
        ll.append((recon(rest, y[rest])[t] - y[t]) ** 2); li.append(((recon(rest, y[rest] - h[rest]) + h)[t] - y[t]) ** 2)
    l0, l1 = float(np.sqrt(np.mean(ll))), float(np.sqrt(np.mean(li)))
    hy = float(np.corrcoef(h[sel], ym)[0, 1]) if h[sel].std() > 0 and ym.std() > 0 else 0.0
    return dict(wall=s, group=MIX[s], flag=l1 - l0, loo_loc=l0, loo_img=l1, sd=float(ym.std()), corr=hy,
                loc=float(np.sqrt(np.mean((pl - y) ** 2))), img=float(np.sqrt(np.mean((pi - y) ** 2))))


def nested_swedish(grids, ks=KS, outers=MIXES):
    res = {}
    for k in ks:
        for O in outers:
            train = [m for m in MIXES if m != O]; inner = []
            for I in train:
                b = fit_prior(grids, [m for m in train if m != I])
                inner += [record(s, k, grids, b) for s in SLABS if MIX[s] == I]
            P = fit_comparators(inner)
            b = fit_prior(grids, train)
            outer = []
            for s in SLABS:
                if MIX[s] == O:
                    r = record(s, k, grids, b); outer.append(dict(rec=r, pred=predict_all(r, P), trust=trust_of(r, P)))
            res[(k, O)] = dict(P=P, inner=inner, outer=outer, prior=b)
    return res


if __name__ == "__main__":
    OUT = H / "result_nested_swedish.json"
    if OUT.exists(): sys.exit("exists")
    grids = {s: g.copy() for s, g in GR.items()}
    R = nested_swedish(grids)
    NAMES = ["loc", "img", "ref", "rawfit", "relfit", "cv", "sd", "corr", "logit", "oracle"]
    res = {"per_slab": {}, "trust": {}, "records": {}, "params": {}}
    for (k, O), v in R.items():
        P = v["P"]
        res["params"][f"{k}|{O}"] = dict(eps=P["eps"], raw_t=P["raw_t"], rel_t=P["rel_t"], n_inner=len(v["inner"]), inner_helped=int(sum(r["loc"] - r["img"] > 0 for r in v["inner"])), prior=list(map(float, v["prior"])))
        for o in v["outer"]:
            r = o["rec"]; s = r["wall"]
            res["per_slab"].setdefault(str(k), {})[s] = {n: o["pred"][n] for n in NAMES}
            res["trust"].setdefault(str(k), {})[s] = {n: bool(t) for n, t in o["trust"].items()}
            res["records"].setdefault(str(k), {})[s] = {a: r[a] for a in ("flag", "loo_loc", "loo_img", "sd", "corr", "loc", "img")} | {"mix": MIX[s]}
    OUT.write_text(json.dumps(res, default=float)); print("written")
    # leakage check (mix holdout)
    rng = np.random.default_rng(5)
    def sig(v):
        P = v["P"]; return (round(P["eps"], 12), P["raw_t"], P["rel_t"], tuple(np.round(v["prior"], 10)), tuple((r["wall"], round(r["flag"], 12), round(r["loc"], 12)) for r in v["inner"]))
    a_ok, b_ok, pos = {}, [], {}
    for O in MIXES:
        pm = {s: g.copy() for s, g in GR.items()}
        for s in SLABS:
            if MIX[s] == O: pm[s] = rng.normal(pm[s].mean(), 10, pm[s].shape)
        r = nested_swedish(pm, outers=[O]); a_ok[O] = all(sig(R[(k, O)]) == sig(r[(k, O)]) for k in KS)
        # positive control: original construction (prior for a training mix fitted on all mixes except itself, i.e. including O)
        def leaky(g):
            out = []
            for I in [m for m in MIXES if m != O]:
                b = fit_prior(g, [m for m in MIXES if m != I]); out += [round(record(s, 4, g, b)["flag"], 12) for s in SLABS if MIX[s] == I]
            return out
        pos[O] = leaky({s: g.copy() for s, g in GR.items()}) != leaky(pm)
        for k in KS:
            pm2 = {s: g.copy() for s, g in GR.items()}
            for s in SLABS:
                if MIX[s] == O:
                    un = np.setdiff1d(np.arange(42), pick(k)); f = pm2[s].ravel().copy(); f[un] = rng.normal(f.mean(), 10, len(un)); pm2[s] = f.reshape(pm2[s].shape)
            r2 = nested_swedish(pm2, ks=[k], outers=[O])
            for x, y in zip(R[(k, O)]["outer"], r2[(k, O)]["outer"]): b_ok.append(x["trust"] == y["trust"] and abs(x["rec"]["flag"] - y["rec"]["flag"]) < 1e-12)
    chk = dict(test_a_all_outcomes_replaced=a_ok, test_b_unmeasured_replaced_all_ok=all(b_ok), n=len(b_ok), positive_control_original_construction_changes=pos)
    chk["passed"] = all(a_ok.values()) and all(b_ok) and all(pos.values())
    (H / "leak_check_swedish.json").write_text(json.dumps(chk, default=str, indent=1)); print(json.dumps(chk, default=str))
