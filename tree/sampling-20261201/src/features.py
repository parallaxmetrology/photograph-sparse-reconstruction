"""Photograph features per 8 in. piece for all 21 walls (no mask, no mass). Writes ../features.npz."""
import io, sys, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
HERE = Path(__file__).resolve().parent.parent
WT = HERE.parent / "wall-test"
sys.path.insert(0, str(WT / "src"))
from common import XM, YM, walls, CHARRED, UNCHARRED
Z = zipfile.ZipFile(WT / "data/DAMAGE.zip")
S, OFF = 16, 0.875
lin = lambda v: np.where(v / 255 <= .04045, v / 255 / 12.92, ((v / 255 + .055) / 1.055) ** 2.4)
LUM = np.array([.2126, .7152, .0722])
out = {}
for w in walls(CHARRED + UNCHARRED):
    n = [x for x in Z.namelist() if x.endswith(f"/{w}_nogrid_crop.jpg") and "__MACOSX" not in x]
    assert len(n) == 1, w
    a = lin(np.asarray(Image.open(io.BytesIO(Z.read(n[0]))).convert("RGB").resize((796, 1564), Image.LANCZOS), float))[::-1]
    F = []
    for y in YM:
        for x in XM:
            px = a[int((y - 4 + OFF) * S):int((y + 4 + OFF) * S), int((x - 4 + OFF) * S):int((x + 4 + OFF) * S)].reshape(-1, 3)
            med = np.median(px, 0)
            dark = -np.log10(np.maximum(px @ LUM, 1e-6))
            F.append([np.log(med[0] / med[2]), -np.log10(med @ LUM), dark.std()])
    out[w] = np.array(F)
np.savez(HERE / "features.npz", **out)
print({w: out[w].shape for w in list(out)[:2]}, len(out), "walls")
