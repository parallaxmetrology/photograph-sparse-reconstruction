import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "joint-20261202/src"))
from jlib import *   # noqa
TOL = 1e-12
def gamma_candidate(y, sel, lx, ly, T, h):
    """Returns dict(gamma, pred, D, E, e, q). y[sel] is the only outcome read for any fit."""
    sel = np.array(sel); k = len(sel)
    e = np.zeros(k); q = np.zeros(k)
    for j, t in enumerate(sel):
        rest = np.delete(sel, j)
        r = arms(y, rest, lx, ly, T, h)          # reads y[rest] only; y[t] absent from every fit
        Dj, Ej = r["preds"]["Do"][t], r["preds"]["Eo"][t]
        q[j] = Ej - Dj; e[j] = y[t] - Dj          # y_j enters only after both predictions fixed
    den = float(q @ q)
    gam = 0.0 if den < TOL else float(np.clip((e @ q) / den, 0, 1))
    full = arms(y, sel, lx, ly, T, h)
    Df, Ef = full["preds"]["Do"], full["preds"]["Eo"]
    return dict(gamma=gam, pred=Df + gam * (Ef - Df), D=Df, E=Ef, e=e, q=q, coefs=full["coefs"])
