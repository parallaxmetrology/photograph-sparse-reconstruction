# Licences and file scope

Copyright (c) 2026 Russell Parrish. The project's original work is released under two licences, and third-party material is identified separately. The full texts are in `LICENSE` (MIT) and `LICENSE-CC-BY-4.0.txt` (Creative Commons Attribution 4.0 International, legal code as published by Creative Commons at https://creativecommons.org/licenses/by/4.0/legalcode.txt). Please cite the project as in `CITATION.cff`.

## 1. MIT: original software

- `REPRODUCE.sh`
- every `*.py` file under `tree/` (the frozen candidate and its development studies, including `tree/swedish-20261201/audit_copy/audit.py`)

The Python files are hash-pinned in `MANIFEST.sha256`, so they carry no licence header; this file and `LICENSE` give their licence.

## 2. CC BY 4.0: original manuscripts, protocol, documentation and figures

- `docs/*.html` (the preregistration draft, methods note and preprint, including their original figures and tables), `docs/*.md` (protocol v4.1, its addenda, plans, results notes, independent verification note)
- `README.md`, `PARAMETERS.md`, `INPUTS.md`, `EXPOSURE_LOG.md`, `ENVIRONMENT.txt`, `CITATION.cff`, this file
- `tree/decision-20261202/PLAN.md`, `PLAN_LAYOUT.md`, `RESULTS.md`
- the computed result files `docs/result_*.json` and `tree/decision-20261202/result_fsri*.json` (our compilation of results; see section 4 on facts)

## 3. Third-party material (not licensed by this project; source attribution and licence terms preserved)

| Material | Where | Source and terms |
|---|---|---|
| FSRI/ATF wall-fire dataset: mass-loss values and wall photographs | not included in the bundle; embedded photographs and photograph-derived panels appear in figures in `docs/*.html` | Fire Safety Research Institute, UL Research Institutes, with the ATF Fire Research Laboratory, "Heat Transfer and Fire Damage Patterns on Walls for Fire Model Validation", Zenodo, doi:10.5281/zenodo.10543089, CC BY 4.0 (NIJ award 15PNIJ-21-GG-04167-RESS). Attribution is required; figure panels derived from the dataset are adapted (cropped, mapped). |
| Photograph features | `tree/sampling-20261201/features.npz` | Numerical features computed by `features.py` from the FSRI wall photographs above; derived from CC BY 4.0 material, attribution as above. |
| Swedish small-slab depth tables and large-slab chart data | omitted from the bundle (`small-slab-grids.json`, `small-slab-tables.json`, `large-slab-A-RWS-vector-ops.json`) | Tabulated depths from Jansson R, Bostrom L, "Spalling of concrete exposed to fire", SP Report 2008:52, SP Technical Research Institute of Sweden (now RISE), public at https://www.diva-portal.org/smash/get/diva2:962482/FULLTEXT01.pdf. The rights remain with its owners and this project grants no licence to them, so the files are not redistributed; `MANIFEST.sha256` keeps their hashes. |
| Swedish registration and linkage files | `tree/swedish-20261201/registration.json`, `audit_copy/image-links.json`, `grid-validation.json`, `extraction-summary.json` | Our registration, linkage and validation records (CC BY 4.0); they refer to RILEM database specimens and photographs (Zenodo doi:10.5281/zenodo.22641358, CC BY 4.0, attribution required), and `audit_copy/library-swedish.json` is a copy of rows from that database (CC BY 4.0). |
| Candidate-source records named in the documents | `docs/*.html` | The Zenodo record of Dong, "Spall-to-Full" (doi:10.5281/zenodo.21948319, CC BY 4.0), the NIJ award records and the cited publications are referenced, not redistributed. Their data were not opened. |
| Software dependencies | not included | NumPy, SciPy, scikit-learn, openpyxl and Pillow keep their own licences; see `ENVIRONMENT.txt`. |

## 4. What is not claimed

No ownership is claimed over the underlying scientific facts, the methods (ordinary kriging, leave-one-out cross-validation, bounded least squares, bootstrap) or third-party datasets. The licences cover this project's expression: its code, text, figures and compilation of results.

## 5. Requested citation

See `CITATION.cff`.
