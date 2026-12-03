#!/bin/sh
# Reproduces the frozen FSRI candidate (D, E, C and donor controls) and checks it against the saved reference.
# Needs tree/wall-test/data/{GENERAL.zip,DAMAGE.zip,unz/} (Zenodo 10.5281/zenodo.10543089; md5s in INPUTS.md).
set -e
cd "$(dirname "$0")/tree"
python3 -I decision-20261202/src/run_fsri.py
python3 -I decision-20261202/src/evaluate_fsri.py > ../reproduction_output.txt
python3 -I - <<'PY'
import json
a=json.load(open('decision-20261202/result_fsri.json')); b=json.load(open('decision-20261202/result_fsri_REFERENCE.json'))
d=max(abs(a[k]['equal_group'][m]-b[k]['equal_group'][m]) for k in a for m in a[k]['equal_group'])
print('max difference in equal-group scores vs reference:', d); assert d<1e-12
PY
