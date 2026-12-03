import sys
from pathlib import Path
import numpy as np
from scipy.spatial import Delaunay
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dlib import *
import lib as L
NYc, NXc = len(YM), len(XM)
ROW = np.arange(55) // NXc; COL = np.arange(55) % NXc
RIM = (ROW == 0) | (ROW == NYc - 1) | (COL == 0) | (COL == NXc - 1)
dist = np.sqrt(D2)
def layout_A(k): return list(L.farthest(dist, CENTRE, k))
def layout_B(k):
    kb = int(np.ceil(k / 2)); rim = np.flatnonzero(RIM); sel = [int(rim[0])]
    while len(sel) < kb:
        m = dist[np.ix_(rim, sel)].min(1); m[np.isin(rim, sel)] = -1; sel.append(int(rim[np.argmax(m)]))
    inter = np.flatnonzero(~RIM)
    while len(sel) < k:
        m = dist[np.ix_(inter, sel)].min(1); m[np.isin(inter, sel)] = -1; sel.append(int(inter[np.argmax(m)]))
    return sel
def inhull(P, S):
    if len(S) < 3: return np.zeros(len(P), bool)
    try: return Delaunay(S).find_simplex(P, tol=1e-9) >= 0
    except Exception: return np.zeros(len(P), bool)
def support_diag(sel):
    sel = np.array(sel); k = len(sel); un = np.setdiff1d(np.arange(55), sel)
    chk = np.array([dist[t, np.delete(sel, j)].min() for j, t in enumerate(sel)])
    sc = dist[np.ix_(un, sel)].min(1)
    hc = np.array([inhull(XY[[t]], XY[np.delete(sel, j)])[0] for j, t in enumerate(sel)])
    hs = inhull(XY[un], XY[sel])
    return dict(check_mean=float(chk.mean()), check_p90=float(np.percentile(chk, 90)), score_mean=float(sc.mean()), score_p90=float(np.percentile(sc, 90)),
                check_outside_hull=float(1 - hc.mean()), score_outside_hull=float(1 - hs.mean()), M=float(abs(chk.mean() - sc.mean()) / sc.mean()))
def layout_P(k):
    """Paired neighbours: m = ceil(k/2) sites by layout A's rule; each remaining measurement goes to the unchosen cell
    nearest (one pitch) to a site, cycling sites in order and taking the neighbour farthest from all other chosen cells (ties lowest index)."""
    m = int(np.ceil(k / 2)); sel = list(L.farthest(dist, CENTRE, m)); sites = list(sel); i = 0
    while len(sel) < k:
        s = sites[i % len(sites)]; i += 1
        nb = [c for c in np.flatnonzero(dist[s] <= 8.0 + 1e-9) if c not in sel]
        if not nb: continue
        far = [dist[c, [t for t in sel if t != s]].min() if len(sel) > 1 else 0 for c in nb]
        sel.append(int(nb[int(np.argmax(far))]))
    return sel
