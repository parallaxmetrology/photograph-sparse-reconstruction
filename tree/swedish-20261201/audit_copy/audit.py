"""Reproduce specimen/image linkage and extract published small-slab tables.

Usage: python3 audit.py COMPLETE_REPORT.pdf
Dependencies: pypdf, Pillow, numpy. No model fitting or outcome scoring.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from pypdf import PdfReader

OUT = Path(__file__).resolve().parent
pdf = Path(sys.argv[1])
reader = PdfReader(pdf)
pages = [p.extract_text() for p in reader.pages]
library = {r[0]: r for r in json.loads((OUT / 'library-swedish.json').read_text())['rows']}
photos = []
for f in sorted((OUT / 'photos').glob('*')):
    sid = re.search(r'Sample(\d+)', f.name)[1]
    if int(sid) >= 571:
        arr = np.asarray(Image.open(f).convert('RGB').resize((64, 64)), dtype=float)
        photos.append((sid, f.name, arr))

(OUT / 'report-images').mkdir(exist_ok=True)
links = []
for idx in range(79, min(274, len(reader.pages))):
    for k, image in enumerate(reader.pages[idx].images):
        if min(image.image.size) < 200:
            continue
        arr = np.asarray(image.image.convert('RGB').resize((64, 64)), dtype=float)
        scores = sorted((float(np.sqrt(np.mean((arr - a) ** 2))), sid, name)
                        for sid, name, a in photos)
        if scores[0][0] >= 5:
            continue
        filename = f'page-{idx+1}-image-{k}.{image.name.split(".")[-1]}'
        (OUT / 'report-images' / filename).write_bytes(image.data)
        links.append(dict(library_id=scores[0][1], archive_filename=scores[0][2],
                          report_page=idx+1, rmse_64px=scores[0][0],
                          runner_up_rmse=scores[1][0], report_image=filename,
                          caption_text=pages[idx]))

tables = []
for idx, text in enumerate(pages):
    match = re.search(r'Spalling measurements on specimen ([A-T]\d+)\b', text)
    if not match or 'Position' not in text:
        continue
    specimen = match[1]
    printed_specimen = specimen
    identity_note = None
    if idx + 1 == 259 and specimen == 'R1':
        specimen = 'R2'
        identity_note = ('Source caption error: Table D.71 and photo caption D.189 say R1; '
                         'the section/test record on p256, plot titles on pp257-259, '
                         'and handwritten R2 in the p258 photo identify R2.')
    grid = []
    for line in text.splitlines():
        values = line.strip().split()
        if len(values) == 8 and values[0] in ('0', '1/5', '2/5', '3/5', '4/5', '1'):
            try:
                grid.append([float(v.replace(',', '.')) for v in values[1:]])
            except ValueError:
                pass
    candidates = [link for link in links
                  if re.search(r'Specimen '+specimen+r' after', link['caption_text'])]
    if specimen in ('R1', 'R2'):
        photo_page = 255 if specimen == 'R1' else 258
        candidates = [link for link in links if link['report_page'] == photo_page]
    table_id = re.search(r'Table\s+(D\.\s*\d+)', text)
    record = dict(specimen=specimen, printed_caption_specimen=printed_specimen,
                  identity_note=identity_note, report_page=idx+1,
                  table=table_id[1].replace(' ', '') if table_id else None,
                  library_ids=[x['library_id'] for x in candidates],
                  row_coordinates=[0, .2, .4, .6, .8, 1],
                  column_coordinates=[0, 1/6, 1/3, .5, 2/3, 5/6, 1],
                  registration_status='Specimen linkage only; heated-opening corners and row/column orientation require verification.')
    if len(grid) == 6:
        values = [v for row in grid for v in row]
        record.update(depth_mm=grid, computed_mean_all_mm=sum(values)/42,
                      computed_max_grid_mm=max(values), observation_type='42 tabulated point values')
    else:
        record.update(depth_mm=None, observation_type='No complete numeric grid transcribed; inspect no-spalling statement and summary zeros. Do not invent 42 observed zeros.')
    record.update(database_mean_mm=[library[x['library_id']][156] for x in candidates],
                  database_max_measured_mm=[library[x['library_id']][157] for x in candidates])
    tables.append(record)

(OUT / 'image-links.json').write_text(json.dumps(links, indent=2))
(OUT / 'small-slab-tables.json').write_text(json.dumps(tables, indent=2))
(OUT / 'report-text.txt').write_text('\n\f\n'.join(pages))
summary = dict(report_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
               report_pages=len(reader.pages), matched_images=len(links),
               unique_matched_ids=len({x['library_id'] for x in links}),
               small_slab_tables=len(tables),
               explicit_42_point_grids=sum(x['depth_mm'] is not None for x in tables),
               embedded_attachment_names=list(reader.attachments))
(OUT / 'extraction-summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
