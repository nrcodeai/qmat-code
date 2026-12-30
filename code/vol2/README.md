# Volume II Code — Advanced Materials & AI Discovery (Ch. 1–12)

Executable simulation scripts, project data CSVs, and the **Q-MAT Discovery Engine MVP** accompanying **Q-MAT Volume II**.

> Filenames follow Volume II's per-volume 1-based numbering (`ch01`–`ch12`).

## Files
| File | Vol. II Ch. / Project | Description |
| :--- | :--- | :--- |
| `ch01_si_sige_materials.py` | Ch. 1 / **P3** | Si/SiGe Vegard law, strain, critical thickness, isotopic enrichment |
| `ch02_wbg_semiconductors.py` | Ch. 2 | Wide-bandgap semiconductors & Overhauser Monte Carlo |
| `ch03_compound_alloys.py` | Ch. 3 / **P4** | Compound semiconductors, bowing & alloy disorder |
| `ch04_high_entropy_semiconductors.py` | Ch. 4 / **P5** | High-entropy semiconductor entropy, Gibbs phase & SQS/IPR |
| `ch05_2d_materials.py` | Ch. 5 / **P6** | 2D Dirac/TMD materials & vdW heterostructure models |
| `ch06_superconducting_photonic.py` | Ch. 6 | Superconducting & photonic materials metrics |
| `ch07_dielectric_interface.py` | Ch. 7 | Dielectrics, interfaces & charge-noise modeling |
| `ch08_materials_screening_funnel.py` | Ch. 8 / **P8** | Multi-stage materials screening funnel |
| `ch09_dft_md_workflows.py` | Ch. 9 / **P1, P2, P9** | Deterministic Quantum ESPRESSO input & SHA-256 provenance generator |
| `ch10_ml_materials_discovery.py` | Ch. 10 / **P10** | Ridge/ensemble ML baseline, split leakage checks & conformal intervals |
| `ch11_generative_bo_design.py` | Ch. 11 / **P11** | Expected Improvement & 2D hypervolume Bayesian optimization loop |
| `ch12_engine_diagram.py` | Ch. 12 | Discovery Engine architecture diagram generator |
| `generate_all_vol2_figures.py` | Ch. 3–12 helper | Runs `ch03`–`ch12` sequentially |
| `data/p4_compound_candidates.csv` | **P4** data | Compound semiconductor candidate table |
| `data/p5_hes_candidates.csv` | **P5** data | High-entropy semiconductor candidate table |
| `data/p8_screening_shortlist.csv` | **P8** data | Screened candidate shortlist table |

## `qmat_engine/` Discovery Engine MVP (Vol. II Ch. 12)
- `qmat_engine/db.py` — 3NF SQLite/PostgreSQL-ready schema with epistemic segregation
- `qmat_engine/etl_seed.py` — Seed ETL loader with CMOS-ban flagging
- `qmat_engine/hashing.py` — Deterministic SHA-256 cache keys
- `qmat_engine/qe_runner.py` — Dry-run-safe Quantum ESPRESSO job wrapper
- `qmat_engine/ranker.py` — CMOS filter + Pareto dominance ranker
- `qmat_engine/api.py` — Typed `FastAPI` REST layer (optional deps: `fastapi`, `pydantic`, `uvicorn`)
- `tests/test_engine.py` — Unit tests (`pytest`)
- `manifests/dataset_manifest.json`, `manifests/dft_provenance_manifest.json`, `manifests/failed_candidates_log.csv`

## How to Run
```bash
# Run an individual chapter script (outputs written to code/vol2/outputs/)
python code/vol2/ch01_si_sige_materials.py

# Run Discovery Engine unit tests (requires pytest)
cd code/vol2/qmat_engine
python -m pytest tests/test_engine.py -v
```
