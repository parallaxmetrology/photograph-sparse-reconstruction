import sys, json
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import numpy as np
from pypdf import PdfReader
from recover import *
from pdfvec import extract
R = PdfReader(PDF)

def axis_max(pg, left_x):
    items = []
    def vis(text, cm, tm, fd, fs):
        t = text.strip()
        if t.replace('.', '').isdigit(): items.append((float(t), tm[4], tm[5]))
    R.pages[pg - 1].extract_text(visitor_text=vis)
    vals = [v for v, x, y in items if x < left_x + 2]       # labels left of the left wall edge
    return max(vals) if vals else None, len(vals)

def chart_page(table_page):
    for pg in range(table_page, table_page + 3):
        polys, _, _ = extract(PDF, pg)
        cand = [p for p in polys if 4 <= len(p['pts']) <= 5 and area(p['pts']) > 2500]
        if any(abs(p['fill'][0] - 0.502) < 0.01 for p in cand): return pg
    return None

def recover_fixed(pg, nx, ny, zmax):
    """Fixed convention validated on A2: X=(j+0.5)/nx, Y=i/(ny-1), z in units of the axis."""
    P, polys, info = camera(pg, zmax); V = vertices(polys)
    out = np.full((ny, nx), np.nan); dist = np.full((ny, nx), np.nan); zs = np.linspace(0, zmax * 1.02, 1200)
    for i in range(ny):
        for j in range(nx):
            X, Y = (j + 0.5) / nx, i / (ny - 1)
            line = np.array([project(P, X, Y, z) for z in zs])
            d = np.sqrt(((V[:, None, :] - line[None, :, :]) ** 2).sum(-1)); k = np.unravel_index(np.argmin(d), d.shape)
            out[i, j] = zs[k[1]]; dist[i, j] = d[k]
    return out, dist, info

if __name__ == '__main__':
    g = {s['specimen']: s for s in json.load(open('audit_copy/small-slab-grids.json'))}
    rows = {}
    for name, s in g.items():
        pg = chart_page(s['report_page']); polys, _, _ = extract(PDF, pg)
        # left x of frame for axis labels
        fl_, wl_ = frame(polys); lx = min(x for p in fl_ + wl_ for x, y in p['pts'])
        zmax, nlab = axis_max(pg, lx)
        out, dist, info = recover_fixed(pg, 7, 6, zmax)
        y = np.array(s['depth_mm']); err = out - y
        rows[name] = dict(chart_page=pg, zmax=zmax, n_labels=nlab, mae=float(np.mean(np.abs(err))), rmse=float(np.sqrt(np.mean(err ** 2))), max_abs=float(np.max(np.abs(err))), bias=float(np.mean(err)),
                          within_2mm=float(np.mean(np.abs(err) <= 2)), median_vertex_dist=float(np.median(dist)), dlt_max_res=float(max(info['dlt_residuals'])))
        print(name, rows[name])
    json.dump(rows, open('recovery_validation_small.json', 'w'), indent=1)
