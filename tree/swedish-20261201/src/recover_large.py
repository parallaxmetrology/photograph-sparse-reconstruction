import sys, json
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import numpy as np
from recover_bands import *
pg = 83
polys, _, _ = extract(PDF, pg); fl_, wl_ = frame(polys); lx = min(x for p in fl_ + wl_ for x, y in p['pts'])
zmax, nlab = axis_max(pg, lx); print('axis max', zmax, 'labels', nlab)
z, st, bands, info = recover_bands(pg, 22, 24, zmax)
print('bands', bands); print('DLT residuals', [round(r, 2) for r in info['dlt_residuals']])
cnt = {k: int((st == k).sum()) for k in ('unique', 'ambiguous', 'inconsistent', 'none')}; print('528 nodes:', cnt)
acc = z[~np.isnan(z)]
print('graph-derived accepted nodes: n=%d, mean %.1f, max %.1f, min %.1f' % (len(acc), acc.mean(), acc.max(), acc.min()))
json.dump(dict(chart='A-RWS (Figure C.6, page 83)', status='GRAPH-DERIVED estimates, not raw measurements; unrecovered nodes are NaN', zmax=zmax, nx=22, ny=24, counts=cnt, depth_mm=[[None if np.isnan(v) else round(float(v), 1) for v in row] for row in z], node_status=st.tolist(), printed_summary=dict(average_mm=29, inner_average_mm=40, max_mm=89)), open('large_A_RWS_graph_derived.json', 'w'))
