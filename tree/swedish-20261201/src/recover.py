"""Vector chart depth recovery test. Frame corners -> DLT projection -> node inversion. Validates against small-slab tables."""
import sys, json
import numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from pdfvec import extract
PDF = '/Users/russellparrish/Documents/Ztoy/output/rilem-swedish-audit/SP_REPORT_2008_52.pdf'

def area(p):
    a = np.array(p); return 0.5 * abs(np.dot(a[:, 0], np.roll(a[:, 1], -1)) - np.dot(a[:, 1], np.roll(a[:, 0], -1)))

def frame(polys):
    """floor + two walls from large grey/white quads."""
    cand = [p for p in polys if 4 <= len(p['pts']) <= 5 and area(p['pts']) > 2500]
    floor = [p for p in cand if abs(p['fill'][0] - 0.502) < 0.01]
    walls = [p for p in cand if abs(p['fill'][0] - 0.753) < 0.01 or (p['fill'] == (1.0, 1.0, 1.0) and area(p['pts']) < 40000 and area(p['pts']) > 2500 and p not in floor)]
    return floor, walls

def dlt(world, img):
    A = []
    for (X, Y, Z), (u, v) in zip(world, img):
        A.append([X, Y, Z, 1, 0, 0, 0, 0, -u * X, -u * Y, -u * Z, -u]); A.append([0, 0, 0, 0, X, Y, Z, 1, -v * X, -v * Y, -v * Z, -v])
    _, _, Vt = np.linalg.svd(np.array(A)); return Vt[-1].reshape(3, 4)

def project(P, X, Y, Z):
    h = P @ np.array([X, Y, Z, 1.0]); return h[:2] / h[2]

def camera(pdf_page, zmax):
    polys, lines, _ = extract(PDF, pdf_page)
    floor, walls = frame(polys)
    assert len(floor) == 1, len(floor)
    fl = floor[0]['pts'][:4]
    # floor corners in drawing order: L, B, R, F  (L=(0,0), B=(0,1), R=(1,1), F=(1,0)) when page-83/130 style
    w = {'L': fl[0], 'B': fl[1], 'R': fl[2], 'F': fl[3]}
    lw = [p for p in walls if min(x for x, y in p['pts']) < w['B'][0] - 1 and max(x for x, y in p['pts']) <= w['B'][0] + 1]
    bw = [p for p in walls if p not in lw]
    left = lw[0]['pts'][:4]; back = bw[0]['pts'][:4]
    top_L = max(left, key=lambda q: q[1] if q[0] < w['B'][0] - 1 else -1e9) if False else None
    # tops: left wall's two top points (higher y), back wall's top-right
    ltops = sorted(left, key=lambda q: -q[1])[:2]; ltops = sorted(ltops, key=lambda q: q[0])   # [top at L side, top at B side]
    btops = sorted(sorted(back, key=lambda q: -q[1])[:2], key=lambda q: q[0])                  # [top at B side, top at R side]
    world = [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0), (0, 0, zmax), (0, 1, zmax), (1, 1, zmax)]
    img = [w['L'], w['B'], w['R'], w['F'], ltops[0], ltops[1], btops[1]]
    P = dlt(world, img)
    res = [np.linalg.norm(project(P, *wd) - np.array(im)) for wd, im in zip(world, img)]
    return P, polys, dict(corners=img, dlt_residuals=[float(r) for r in res])

def vertices(polys):
    pts = np.array([q for p in polys if p['fill'] != (0, 0, 0) and p['fill'] != (1.0, 1.0, 1.0) and abs(p['fill'][0] - 0.502) > 0.01 and abs(p['fill'][0] - 0.753) > 0.01 for q in p['pts']])
    return np.unique(np.round(pts, 2), axis=0)

def recover(pdf_page, nx, ny, zmax, known=None):
    P, polys, info = camera(pdf_page, zmax)
    V = vertices(polys); out = np.full((ny, nx), np.nan); dist = np.full((ny, nx), np.nan)
    zs = np.linspace(0, zmax * 1.02, 800)
    for i in range(ny):
        for j in range(nx):
            X, Y = j / (nx - 1), i / (ny - 1)
            line = np.array([project(P, X, Y, z) for z in zs])
            # distance from each vertex to the polyline (nearest sample), take best vertex
            d = np.sqrt(((V[:, None, :] - line[None, :, :]) ** 2).sum(-1)); k = np.unravel_index(np.argmin(d), d.shape)
            out[i, j] = zs[k[1]]; dist[i, j] = d[k]
    return out, dist, info, P, V
