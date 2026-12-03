"""Recovery with band-consistency disambiguation. Validate on small slabs (known grids), then apply to large charts (graph-derived only)."""
import sys, json, re
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import numpy as np
from recover_run import *

def legend_bands(pg, polys):
    items = []
    def vis(text, cm, tm, fd, fs):
        m = re.fullmatch(r'\s*(\d+)\s*-\s*(\d+)\s*', text)
        if m: items.append((int(m.group(1)), int(m.group(2)), tm[5]))
    R.pages[pg - 1].extract_text(visitor_text=vis)
    sw = [p for p in polys if 4 <= len(p['pts']) <= 5 and 5 < area(p['pts']) < 80 and p['fill'] not in ((0, 0, 0), (1.0, 1.0, 1.0))]
    mapping = {}
    for lo, hi, y in items:
        best = min(sw, key=lambda p: abs(np.mean([q[1] for q in p['pts']]) - (y + 2.5)), default=None)
        if best is not None: mapping[tuple(round(c, 3) for c in best['fill'])] = (lo, hi)
    return mapping

def recover_bands(pg, nx, ny, zmax, tol_vertex=0.3, merge_mm=2.5, touch=0.25):
    P, polys, info = camera(pg, zmax); bands = legend_bands(pg, polys)
    surf = [p for p in polys if tuple(round(c, 3) for c in p['fill']) in bands]
    V = []; owner = []
    for k, p in enumerate(surf):
        for q in p['pts']: V.append(q); owner.append(k)
    V = np.array(V); owner = np.array(owner)
    zs = np.linspace(0, zmax * 1.02, 1500)
    z_out = np.full((ny, nx), np.nan); status = np.empty((ny, nx), object)
    for i in range(ny):
        for j in range(nx):
            X, Y = (j + 0.5) / nx, i / (ny - 1)
            line = np.array([project(P, X, Y, z) for z in zs])
            d = np.sqrt(((V[:, None, :] - line[None, :, :]) ** 2).sum(-1)); kz = d.argmin(1); dm = d.min(1)
            cand = sorted(set(round(float(zs[kz[v]]), 1) for v in np.where(dm <= tol_vertex)[0]))
            clusters = []
            for z in cand:
                if clusters and z - clusters[-1][-1] <= merge_mm: clusters[-1].append(z)
                else: clusters.append([z])
            good = []
            for cl in clusters:
                z = float(np.mean(cl)); p = project(P, X, Y, z)
                touching = owner[np.hypot(V[:, 0] - p[0], V[:, 1] - p[1]) <= touch].tolist()
                ok = len(touching) > 0
                for k in set(touching):
                    lo, hi = bands[tuple(round(c, 3) for c in surf[k]['fill'])]
                    if not (lo - 0.7 <= z <= hi + 0.7): ok = False
                if ok: good.append(z)
            if len(good) == 1: z_out[i, j] = good[0]; status[i, j] = 'unique'
            elif len(good) == 0: status[i, j] = 'none' if not clusters else 'inconsistent'
            else: status[i, j] = 'ambiguous'
    return z_out, status, bands, info

if __name__ == '__main__':
    g = {s['specimen']: s for s in json.load(open('audit_copy/small-slab-grids.json'))}
    tot = dict(n=0, unique=0, errs=[]); per = {}
    for name, s in g.items():
        pg = chart_page(s['report_page']); z, st, bands, info = recover_bands(pg, 7, 6, 200.0)
        y = np.array(s['depth_mm']); acc = ~np.isnan(z); err = (z - y)[acc]
        per[name] = dict(bands=len(bands), unique=int(acc.sum()), of=42, mae=float(np.mean(abs(err))) if acc.any() else None, max_abs=float(np.max(abs(err))) if acc.any() else None,
                         within2=float(np.mean(abs(err) <= 2)) if acc.any() else None, status={k: int((st == k).sum()) for k in ('unique', 'ambiguous', 'inconsistent', 'none')})
        tot['n'] += 42; tot['unique'] += int(acc.sum()); tot['errs'] += list(err); print(name, per[name])
    e = np.array(tot['errs']); print('\nALL small slabs: accepted %d of %d (%.2f); MAE %.2f; within 2 mm %.3f; within 5 mm %.3f; max %.1f' % (tot['unique'], tot['n'], tot['unique'] / tot['n'], np.mean(abs(e)), np.mean(abs(e) <= 2), np.mean(abs(e) <= 5), np.max(abs(e))))
    json.dump(dict(per=per, summary=dict(accepted=tot['unique'], total=tot['n'], mae=float(np.mean(abs(e))), within2=float(np.mean(abs(e) <= 2)), within5=float(np.mean(abs(e) <= 5)), max_abs=float(np.max(abs(e))), errors=[float(v) for v in e])), open('recovery_validation_small_bands.json', 'w'), indent=1)
