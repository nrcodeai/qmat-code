# Q-MAT Code Repository

Companion **code-only** repository (`.py`, `.json`, `.csv`) for *Q-MAT: Building Affordable Quantum Computers — A Materials-to-System Engineering Guide*.

> **Scope note:** This repository intentionally distributes only source code and structured data files (`.py`, `.json`, `.csv`). Book manuscripts, PDFs, figures, and publishing build scripts are excluded.

## Four-Volume Code Map

| Volume | Directory | Chapters / Scope | Key Projects & Artifacts |
| :--- | :--- | :--- | :--- |
| **Volume I** | [`code/vol1/`](code/vol1/) | Ch. 1–11 (Foundations & Architectures) | **P7** spin quantum dot (`ch07_spin_qubits.py`), **P18** auditable MCDA selector (`ch11_mcda_selector.py` + `ch11_mcda_raw_metrics_template.csv`) |
| **Volume II** | [`code/vol2/`](code/vol2/) | Ch. 12–23 (Vol. II Ch. 1–12: Materials & AI Discovery) | **P1–P6, P8–P11**, project CSVs in `data/`, **`qmat_engine/`** Discovery Engine MVP (SQLite schema, SHA-256 hashing, Pareto ranker, FastAPI layer, `pytest` suite, JSON/CSV provenance manifests) |
| **Volume III** | [`code/vol3/`](code/vol3/) | Ch. 24–33 (Vol. III Ch. 1–10: Hardware Eng. & Labs) | **P12** cryo/cryo-CMOS (`ch03`–`ch04`), **P16** CAD studio (`ch07_prototype_cad_studio.py`), **P17** Tier-1 lab planner (`ch10_tiered_lab_planner.py`) |
| **Volume IV** | [`code/vol4/`](code/vol4/) | Ch. 34–42 (Vol. IV Ch. 1–9: Prototypes, Economics & Synthesis) | **P14** cost calculator (`ch02_cost_calculator.py`), **P15** prototype yield (`ch01_prototype_yield.py`), **P19** capstone synthesis (`ch42_synthesis_cost_cascade.py` + JSON parameter & benchmark card) |

See [`CODE_MANIFEST.md`](CODE_MANIFEST.md) for the complete file-by-file inventory, status, run commands, and expected outputs.

## Quick Start

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux:        source .venv/bin/activate

pip install -r requirements.txt
```

Run any chapter script directly (generated plots are written to an `outputs/` subfolder next to the script and ignored by git):

```bash
python code/vol1/ch11_mcda_selector.py
python code/vol4/ch42_synthesis_cost_cascade.py
```

Run the Volume II Discovery Engine MVP unit tests:

```bash
cd code/vol2/qmat_engine
python -m pytest tests/test_engine.py -v
```

## Notes
- Plotting scripts use `Path(__file__).resolve().parent / "outputs"` for cross-platform output handling.
- Optional packages (`qiskit`, `fastapi`, `pydantic`, `uvicorn`, `pytest`) are listed in `requirements.txt`.
- Cost models use normalized dimensionless units where noted; no fabricated vendor quotes are included.
- Epistemic tagging follows the Q-MAT convention (`[FACT]`, `[EXP]`, `[COMP]`, `[HYP]`, `[QMAT]`).
