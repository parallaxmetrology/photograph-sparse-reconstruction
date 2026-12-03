"""Minimal vector extractor with pypdf: returns filled polygons (page units, y up) with fill colour, and stroked lines."""
import re, numpy as np
from pypdf import PdfReader
from pypdf.generic import ContentStream

def mat_mul(a, b): return a @ b
def extract(pdf_path, page_no):
    r = PdfReader(pdf_path); page = r.pages[page_no - 1]
    cs = ContentStream(page.get_contents(), r)
    ctm = np.eye(3); stack = []; fill = (0, 0, 0); stroke = (0, 0, 0)
    path = []; cur = None; polys = []; lines = []
    def tp(x, y): v = np.array([x, y, 1.0]) @ ctm; return (float(v[0]), float(v[1]))
    for operands, op in cs.operations:
        op = op.decode() if isinstance(op, bytes) else op
        f = lambda i: float(operands[i])
        if op == 'q': stack.append((ctm.copy(), fill, stroke))
        elif op == 'Q' and stack: ctm, fill, stroke = stack.pop()
        elif op == 'cm': a, b, c, d, e, g = [float(x) for x in operands]; ctm = np.array([[a, b, 0], [c, d, 0], [e, g, 1]]) @ ctm
        elif op == 'm': cur = [tp(f(0), f(1))]; path.append(cur)
        elif op == 'l' and cur is not None: cur.append(tp(f(0), f(1)))
        elif op == 'c' and cur is not None: cur.append(tp(f(4), f(5)))
        elif op == 'v' and cur is not None: cur.append(tp(f(2), f(3)))
        elif op == 'y' and cur is not None: cur.append(tp(f(2), f(3)))
        elif op == 're':
            x, y, w, h = [float(v) for v in operands]; cur = [tp(x, y), tp(x + w, y), tp(x + w, y + h), tp(x, y + h)]; path.append(cur)
        elif op == 'h' and cur is not None: cur.append(cur[0])
        elif op in ('rg', 'sc', 'scn') and len(operands) == 3: fill = tuple(float(v) for v in operands)
        elif op == 'g' or (op in ('sc', 'scn') and len(operands) == 1): fill = (float(operands[0]),) * 3
        elif op == 'RG' or (op in ('SC', 'SCN') and len(operands) == 3): stroke = tuple(float(v) for v in operands)
        elif op in ('f', 'F', 'f*', 'B', 'B*', 'b', 'b*'):
            for p in path:
                if len(p) >= 3: polys.append(dict(pts=p, fill=fill))
            if op in ('B', 'B*', 'b', 'b*'):
                for p in path: lines.append(dict(pts=p, stroke=stroke))
            path = []; cur = None
        elif op in ('S', 's'):
            for p in path: lines.append(dict(pts=p, stroke=stroke))
            path = []; cur = None
        elif op == 'n': path = []; cur = None
    return polys, lines, page
