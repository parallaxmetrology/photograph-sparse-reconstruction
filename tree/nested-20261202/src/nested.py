"""Nested, group-aware FSRI evaluation. nested_fsri(mass) returns everything; the leakage check calls it with perturbed mass."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import *   # noqa: F401,F403

_cache = {}


def ctx(mass, groups, k):
    key = (id(mass), frozenset(groups), k)
    if key not in _cache:
        _cache[key] = (fit_prior(mass, groups), *fit_kernel(mass, groups, k))
    return _cache[key]


def inner_records(mass, O, k):
    train = [f for f in FIRES if f != O]; recs = []
    for I in train:
        groups = [f for f in train if f != I]
        b, lx, ly = ctx(mass, groups, k)
        for w in walls([I]):
            r = record(w, k, mass, b, lx, ly); r["group"] = I; recs.append(r)
    return recs


def outer_records(mass, O, k, arrays=False):
    train = [f for f in FIRES if f != O]
    b, lx, ly = ctx(mass, train, k)
    out = []
    for w in walls([O]):
        r = record(w, k, mass, b, lx, ly, arrays=arrays); r["group"] = O; out.append(r)
    return out, (b, lx, ly)


def nested_fsri(mass, ks=KS, outers=FIRES, arrays=False):
    res = {}
    for k in ks:
        for O in outers:
            inner = inner_records(mass, O, k)
            P = fit_comparators(inner)
            outer, (b, lx, ly) = outer_records(mass, O, k, arrays=arrays)
            preds = []
            for r in outer:
                p = predict_all(r, P); tr = trust_of(r, P)
                preds.append(dict(rec=r, pred=p, trust=tr))
            res[(k, O)] = dict(P=P, inner=inner, outer=preds, prior=b, kern=(lx, ly))
    return res
