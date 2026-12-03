"""Shared loading for the wall test. Definitions follow ../PROTOCOL.md."""
import io, itertools, zipfile
from pathlib import Path

import numpy as np
import openpyxl
from PIL import Image
from scipy.interpolate import Akima1DInterpolator, griddata

Image.MAX_IMAGE_PIXELS = None
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CHARRED = ["BURN", "CRIB", "CRIF", "GASB", "HEPT"]
UNCHARRED = ["GASA", "UPCH"]
PUBLISHED = {"BURN": 17.24, "CRIB": 14.88, "CRIF": 14.78, "GASB": 14.43, "HEPT": 12.97}

# Sheet coordinates in inches: x from the left, y from the bottom.
CELL = 0.5
XC = np.arange(4 + CELL / 2, 44, CELL)          # measured region x: 4..44
YC = np.arange(4 + CELL / 2, 92, CELL)          # measured region y: 4..92
XM = np.arange(8, 41, 8, dtype=float)           # mass sample centres
YM = np.arange(8, 89, 8, dtype=float)
EXTRAP = ["linear", "interp", "none"]
REFINE = ["grid", "interp"]


def walls(fires):
    return [f"{f}_GWB_{r}" for f in fires for r in (1, 2, 3)]


def load_mass():
    """{wall: 11 x 5 array of mass loss ratio in %, row 0 = lowest y}."""
    wb = openpyxl.load_workbook(DATA / "unz/GENERAL/data_mass.xlsx", data_only=True)
    out = {}
    for ws in wb.worksheets:
        name = ws["L2"].value
        if not isinstance(name, str) or "_GWB_" not in name:
            continue
        xs = [ws.cell(3, c).value for c in range(19, 24)]
        ys = [ws.cell(r, 18).value for r in range(4, 15)]
        assert xs == list(XM) and ys == list(YM[::-1]), (name, xs, ys)
        ratio = np.array([[ws.cell(r, c).value for c in range(19, 24)] for r in range(4, 15)], float)
        out[name] = (1.0 - ratio[::-1]) * 100.0
    return out


def _makima_2d(x, y, z, xq, yq):
    tmp = np.array([Akima1DInterpolator(x, row, method="makima")(xq, extrapolate=False) for row in z])
    out = np.full((len(yq), len(xq)), np.nan)
    for j in np.flatnonzero(np.isfinite(tmp).all(axis=0)):   # columns inside the x range
        out[:, j] = Akima1DInterpolator(y, tmp[:, j], method="makima")(yq, extrapolate=False)
    return out


def refine(m, extrap, ref):
    """Mass loss on the 0.5 in. mesh (len(YC) x len(XC)); NaN where the method gives none."""
    x, y, z = XM, YM, m
    if extrap != "none":
        xe = np.concatenate([[0.0], XM, [48.0]])
        ye = np.concatenate([[0.0], YM, [96.0]])
        if extrap == "linear":
            # ring cells lie halfway between the nearest measured cell and a zero 8 in. further out
            ze = np.pad(m, 1, mode="edge")
            ze[0, :] *= 0.5; ze[-1, :] *= 0.5
            ze[:, 0] *= 0.5; ze[:, -1] *= 0.5
            ze[0, 0] *= 2; ze[0, -1] *= 2; ze[-1, 0] *= 2; ze[-1, -1] *= 2
        else:
            xo = np.concatenate([[-8.0], XM, [56.0]])
            yo = np.concatenate([[-8.0], YM, [104.0]])
            ze = _makima_2d(xo, yo, np.pad(m, 1), xe, ye)
            ze[1:-1, 1:-1] = m
        x, y, z = xe, ye, ze
    X, Y = np.meshgrid(XC, YC)
    if ref == "grid":
        px, py = np.meshgrid(x, y)
        return griddata((px.ravel(), py.ravel()), z.ravel(), (X, Y), method="cubic")
    return _makima_2d(x, y, z, XC, YC)


def _cells(png_bytes):
    """Fraction of mask pixels in each 0.5 in. cell of the measured region."""
    im = Image.open(io.BytesIO(png_bytes))
    a = np.asarray(im.convert("RGBA"))
    W, H = 2985, 5865
    assert a.shape[:2] == (H, W), a.shape
    # masks are exported as 40 % green flattened on white: mask (153, 255, 153), background white
    green = (a[..., 1] > 200) & (a[..., 0] < 204) & (a[..., 2] < 204) & (a[..., 3] > 0)
    g = green[::-1]                              # row 0 = bottom of photograph
    off = 0.875                                  # 48 x 96 sheet centred in 49.75 x 97.75
    out = np.zeros((len(YC), len(XC)))
    for i, yc in enumerate(YC):
        r0 = int(round((yc - CELL / 2 + off) * 60))
        for j, xc in enumerate(XC):
            c0 = int(round((xc - CELL / 2 + off) * 60))
            out[i, j] = g[r0:r0 + 30, c0:c0 + 30].mean()
    return out, float(green.mean())


def load_mask(zf, wall, kind):
    hits = [n for n in zf.namelist()
            if n.endswith(f"{wall}_damage_mask_{kind}.png") and "__MACOSX" not in n]
    assert len(hits) == 1, (wall, kind, hits)
    return _cells(zf.read(hits[0]))


def open_damage():
    return zipfile.ZipFile(DATA / "DAMAGE.zip")


def line_mean(field, linefrac):
    ok = np.isfinite(field) & (linefrac > 0)
    return float((field[ok] * linefrac[ok]).sum() / linefrac[ok].sum())
