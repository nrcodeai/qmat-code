# Volume II Code — Advanced Materials & AI Discovery (Ch. 12–23 / Vol. II Ch. 1–12)

Executable simulation scripts, project data CSVs, and the **Q-MAT Discovery Engine MVP** accompanying **Q-MAT Volume II**.

> Original filenames use series-wide chapter numbering (`ch12`–`ch23`), corresponding to Volume II Chapters 1–12.

## Files
| File | Vol. II Ch. / Project | Description |
| :--- | :--- | :--- |
| `ch12_si_sige_materials.py` | Ch. 1 (Ser. 12) / **P3** | Si/SiGe Vegard law, strain, critical thickness, isotopic enrichment |
| `ch13_wbg_semiconductors.py` | Ch. 2 (Ser. 13) | Wide-bandgap semiconductors & Overhauser Monte Carlo |
| `ch14_compound_alloys.py` | Ch. 3 (Ser. 14) / **P4** | Compound semiconductors, bowing & alloy disorder |
| `ch15_high_entropy_semiconductors.py` | Ch. 4 (Ser. 15) / **P5** | High-entropy semiconductor entropy, Gibbs phase & SQS/IPR |
| `ch16_2d_materials.py` | Ch. 5 (Ser. 16) / **P6** | 2D Dirac/TMD materials & vdW heterostructure models |
| `ch17_superconducting_photonic.py` | Ch. 6 (Ser. 17) | Superconducting & photonic materials metrics |
| `ch18_dielectric_interface.py` | Ch. 7 (Ser. 18) | Dielectrics, interfaces & charge-noise modeling |
| `ch19_materials_screening_funnel.py` | Ch. 8 (Ser. 19) / **P8** | Multi-stage materials screening funnel |
| `ch20_dft_md_workflows.py` | Ch. 9 (Ser. 20) / **P1, P2, P9** | Deterministic Quantum ESPRESSO input & SHA-256 provenance generator |
| `ch21_ml_materials_discovery.py` | Ch. 10 (Ser. 21) / **P10** | Ridge/ensemble ML baseline, split leakage checks & conformal intervals |
| `ch22_generative_bo_design.py` | Ch. 11 (Ser. 22) / **P11** | Expected Improvement & 2D hypervolume Bayesian optimization loop |
| `ch23_engine_diagram.py` | Ch. 12 (Ser. 23) | Discovery Engine architecture diagram generator |
| `generate_all_vol2_figures.py` | Ch. 3–12 helper | Runs `ch14`–`ch23` sequentially |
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
python code/vol2/ch12_si_sige_materials.py

# Run Discovery Engine unit tests (requires pytest)
cd code/vol2/qmat_engine
python -m pytest tests/test_engine.py -v
```
