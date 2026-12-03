"""Revisions RV (visibility gate) and RS (LOO-fitted prior scale), evaluated with the nested procedure. Defined in ../ADDENDUM_REVISIONS.md before this ran.
Writes ../result_revisions.json (refuses to overwrite)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nested import *            # noqa  (FSRI machinery)
import nested_swedish as NS      # noqa  (Swedish machinery; module body only defines things)
H = Path(__file__).resolve().parent.parent
OUT = H / "result_revisions.json"
if OUT.exists(): sys.exit("exists")
SGRID = [0.0, 0.5, 1.0, 1.5, 2.0]


def fit_or(train):
    vs = [r["vis"] for r in train]; groups = [r["group"] for r in train]; best = None
    for t in thresholds_for(vs):
        ch = [r["img"] if (r["flag"] < 0 or r["vis"] < t) else r["loc"] for r in train]
        m = group_mean(ch, groups); n = sum((r["flag"] < 0 or r["vis"] < t) for r in train)
        if best is None or m < best[0] - 1e-12 or (abs(m - best[0]) <= 1e-12 and n < best[2]): best = (m, t, n)
    return best[1]


def rs_choose(loo_by_s):
    best = min(loo_by_s.values()); return min(s for s, v in loo_by_s.items() if v <= best + 1e-12)


# ---- FSRI extended record
def ext_fsri(r, mass, b, lx, ly):
    w, k = r["wall"], r["k"]; y = mass[w]; h = index_h(w, b); sel = np.array(SEL[k]); un = np.setdiff1d(np.arange(55), sel)
    r["vis"] = float(h[sel].std() / (h.std() + 1e-12))
    loo = {}
    for s in SGRID:
        e = []
        for j in range(k):
            rest = np.delete(sel, j); t = sel[j]; e.append((recon(rest, y[rest] - s * h[rest], lx, ly)[t] + s * h[t] - y[t]) ** 2)
        loo[s] = float(np.sqrt(np.mean(e)))
    s = rs_choose(loo); p = recon(sel, y[sel] - s * h[sel], lx, ly) + s * h; p[sel] = y[sel]
    r["s_star"] = s; r["rs"] = float(np.sqrt(np.mean((p - y) ** 2))); r["rs_loo"] = loo
    return r


def run_fsri():
    mass = load_mass_dict(); out = {}
    for k in KS:
        for O in FIRES:
            train = [f for f in FIRES if f != O]; inner = []
            for I in train:
                b, lx, ly = ctx(mass, [f for f in train if f != I], k)
                for w in walls([I]):
                    r = record(w, k, mass, b, lx, ly); r["group"] = I; inner.append(ext_fsri(r, mass, b, lx, ly))
            P = fit_comparators(inner); t_or = fit_or(inner); t_v = fit_cut(inner, "vis", +1)
            b, lx, ly = ctx(mass, train, k)
            for w in walls([O]):
                r = ext_fsri(dict(record(w, k, mass, b, lx, ly), group=O), mass, b, lx, ly)
                pr = predict_all(r, P)
                tr = {"ref": r["flag"] < 0, "RV": (r["flag"] < 0 or r["vis"] < t_or), "RValone": r["vis"] < t_v}
                pr["RV"] = r["img"] if tr["RV"] else r["loc"]; pr["RValone"] = r["img"] if tr["RValone"] else r["loc"]; pr["RS"] = r["rs"]
                out.setdefault(str(k), {})[w] = dict(pred=pr, trust={n: bool(v) for n, v in tr.items()}, rec={a: r[a] for a in ("flag", "loc", "img", "vis", "s_star", "rs", "loc_un", "img_un")}, t_or=t_or, t_v=t_v)
    return out


# ---- Swedish extended record
def ext_sw(r, grids, b):
    s_ = r["wall"]; y = grids[s_].ravel(); h = NS.FEAT[s_] @ b; sel = np.array(NS.pick(r["k"])); k = r["k"]
    r["vis"] = float(h[sel].std() / (h.std() + 1e-12)); loo = {}
    for s in SGRID:
        e = []
        for j in range(k):
            rest = np.delete(sel, j); t = sel[j]; e.append((NS.recon(rest, y[rest] - s * h[rest])[t] + s * h[t] - y[t]) ** 2)
        loo[s] = float(np.sqrt(np.mean(e)))
    s = rs_choose(loo); p = NS.recon(sel, y[sel] - s * h[sel]) + s * h; p[sel] = y[sel]
    r["s_star"] = s; r["rs"] = float(np.sqrt(np.mean((p - y) ** 2)))
    return r


def run_sw():
    grids = {s: g.copy() for s, g in NS.GR.items()}; out = {}
    for k in NS.KS:
        for O in NS.MIXES:
            train = [m for m in NS.MIXES if m != O]; inner = []
            for I in train:
                b = NS.fit_prior(grids, [m for m in train if m != I])
                for s in NS.SLABS:
                    if NS.MIX[s] == I: r = NS.record(s, k, grids, b); r["k"] = k; inner.append(ext_sw(r, grids, b))
            P = fit_comparators(inner); t_or = fit_or(inner); t_v = fit_cut(inner, "vis", +1)
            b = NS.fit_prior(grids, train)
            for s in NS.SLABS:
                if NS.MIX[s] == O:
                    r = NS.record(s, k, grids, b); r["k"] = k; r = ext_sw(r, grids, b); pr = predict_all(r, P)
                    tr = {"ref": r["flag"] < 0, "RV": (r["flag"] < 0 or r["vis"] < t_or), "RValone": r["vis"] < t_v}
                    pr["RV"] = r["img"] if tr["RV"] else r["loc"]; pr["RValone"] = r["img"] if tr["RValone"] else r["loc"]; pr["RS"] = r["rs"]
                    out.setdefault(str(k), {})[s] = dict(pred=pr, trust={n: bool(v) for n, v in tr.items()}, mix=NS.MIX[s], rec={a: r[a] for a in ("flag", "loc", "img", "vis", "s_star", "rs")})
    return out


NAMES = ["loc", "img", "ref", "rawfit", "relfit", "cv", "sd", "corr", "logit", "RV", "RValone", "RS", "oracle"]


def summarize(D, group_of):
    S = {}
    for k, W in D.items():
        gs = sorted({group_of(w, v) for w, v in W.items()})
        pt = {n: {g: float(np.mean([v["pred"][n] for w, v in W.items() if group_of(w, v) == g])) for g in gs} for n in NAMES}
        eg = {n: float(np.mean(list(pt[n].values()))) for n in NAMES}; sw = {n: float(np.mean([v["pred"][n] for v in W.values()])) for n in NAMES}
        cnt = lambda d: dict(better=int(sum(x > 1e-9 for x in d.values())), worse=int(sum(x < -1e-9 for x in d.values())), tied=int(sum(abs(x) <= 1e-9 for x in d.values())))
        vsl = {n: {g: pt["loc"][g] - pt[n][g] for g in gs} for n in NAMES}; vsr = {n: {g: pt["ref"][g] - pt[n][g] for g in gs} for n in NAMES}
        dec = {}
        for n in ("ref", "RV", "RValone"):
            wt = [w for w, v in W.items() if v["trust"][n] and v["rec"]["img"] > v["rec"]["loc"]]; mb = [w for w, v in W.items() if (not v["trust"][n]) and v["rec"]["img"] < v["rec"]["loc"]]
            dec[n] = dict(trust=int(sum(v["trust"][n] for v in W.values())), wrong_trust=len(wt), wrong_trust_cost=float(np.mean([W[w]["rec"]["img"] - W[w]["rec"]["loc"] for w in wt])) if wt else 0.0,
                          missed=len(mb), missed_gain=float(np.mean([W[w]["rec"]["loc"] - W[w]["rec"]["img"] for w in mb])) if mb else 0.0)
        S[k] = dict(per_group=pt, equal_group=eg, surface_weighted=sw, vs_loc={n: cnt(vsl[n]) for n in NAMES}, vs_ref={n: cnt(vsr[n]) for n in NAMES}, group_diff_vs_loc={n: vsl[n] for n in ("RV", "RValone", "RS", "ref")}, decisions=dec)
    return S


if __name__ == "__main__":
    F = run_fsri(); SWD = run_sw()
    SF = summarize(F, lambda w, v: w[:4]); SS = summarize(SWD, lambda w, v: v["mix"])
    # mechanism checks stated in the addendum
    mech = json.loads((H / "result_mechanism.json").read_text())["rows"]; slope = {r["wall"]: r["y_h_slope"] for r in mech if r["k"] == 5}
    chk = {}
    for k in ("5", "8", "12"):
        W = F[k]; ws = sorted(W); chk[f"s_star_vs_within_wall_slope_k{k}"] = float(spearmanr([W[w]["rec"]["s_star"] for w in ws], [slope[w] for w in ws])[0])
        chk[f"s_star_mean_by_type_k{k}"] = {f: float(np.mean([W[w]["rec"]["s_star"] for w in ws if w.startswith(f)])) for f in FIRES}
    for k in ("4", "6", "9"):
        W = SWD[k]; hp = [s for s, v in W.items() if v["rec"]["img"] < v["rec"]["loc"]]; hu = [s for s in W if s not in hp]
        chk[f"swedish_vis_k{k}"] = dict(helped=hp, mean_vis_helped=float(np.mean([W[s]["rec"]["vis"] for s in hp])) if hp else None, mean_vis_hurt=float(np.mean([W[s]["rec"]["vis"] for s in hu])) if hu else None,
                                         spearman_vis_vs_gain=float(spearmanr([W[s]["rec"]["vis"] for s in W], [W[s]["rec"]["loc"] - W[s]["rec"]["img"] for s in W])[0]),
                                         s_star=[W[s]["rec"]["s_star"] for s in sorted(W)], slabs=sorted(W))
    OUT.write_text(json.dumps(dict(fsri=SF, swedish=SS, checks=chk, fsri_walls=F, swedish_slabs=SWD), default=float)); print("written")
    for k in ("5", "8", "12"):
        print("FSRI k", k, {n: round(v, 3) for n, v in SF[k]["equal_group"].items()}); print("  RV/RValone/RS vs loc", {n: tuple(SF[k]["vs_loc"][n].values()) for n in ("RV", "RValone", "RS", "ref")}); print("  vs ref", {n: tuple(SF[k]["vs_ref"][n].values()) for n in ("RV", "RValone", "RS")}); print("  dec", {n: tuple(round(x, 2) for x in d.values()) for n, d in SF[k]["decisions"].items()})
    for k in ("4", "6", "9"):
        print("SWE k", k, {n: round(v, 2) for n, v in SS[k]["equal_group"].items()}); print("  vs loc", {n: tuple(SS[k]["vs_loc"][n].values()) for n in ("RV", "RValone", "RS", "ref")}); print("  dec", {n: tuple(round(x, 2) for x in d.values()) for n, d in SS[k]["decisions"].items()})
    print(json.dumps(chk, indent=1, default=float))
