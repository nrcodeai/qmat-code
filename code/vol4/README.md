# Volume IV Code — Prototypes, Economics & Synthesis (Ch. 34–42 / Vol. IV Ch. 1–9)

Executable simulation scripts and JSON artifacts accompanying **Q-MAT Volume IV**: *Systems: Prototypes, Economics, Reliability, and Commercialization*.

> Original filenames preserve Volume IV's local 1-based numbering (`ch01`–`ch08`) plus the terminal capstone script (`ch42_synthesis_cost_cascade.py`, Vol. IV Ch. 9).

## Files
| File | Vol. IV Ch. / Project | Description |
| :--- | :--- | :--- |
| `ch01_prototype_yield.py` | Ch. 1 (Ser. 34) / **P15** | Multi-qubit prototype yield & staged-gate modeling |
| `ch02_cost_calculator.py` | Ch. 2 (Ser. 35) / **P14** | Parametric logical-qubit cost & TCO calculator |
| `ch03_ai_cost_sobol.py` | Ch. 3 (Ser. 36) | Sobol global sensitivity & Bayesian cost optimization |
| `ch04_reliability_weibull.py` | Ch. 4 (Ser. 37) | Weibull survival & dilution-refrigerator availability |
| `ch05_research_power_doe.py` | Ch. 5 (Ser. 38) | Statistical power & DoE sample-size analysis |
| `ch06_fair_audit_demo.py` | Ch. 6 (Ser. 39) | FAIR data & false-discovery-rate (FDR) control demo |
| `ch07_rd_lab_cpm_runway.py` | Ch. 7 (Ser. 40) | R&D lab CPM launch schedule & burn-rate runway |
| `ch08_ftqc_wright_scaling.py` | Ch. 8 (Ser. 41) | Wright's-law learning curve & FTQC iso-cost contours |
| `ch42_synthesis_cost_cascade.py` | Ch. 9 (Ser. 42) / **P19** | End-to-end cost-cascade Monte Carlo & Benchmark Card generator |
| `ch42_cascade_params.json` | Ch. 9 (Ser. 42) / **P19** | Provenance-tagged normalized input parameters |
| `ch42_benchmark_card.json` | Ch. 9 (Ser. 42) / **P19** | Generated Q-MAT Benchmark Card output |

## How to Run
```bash
python code/vol4/ch42_synthesis_cost_cascade.py
```
Plots are saved to `code/vol4/outputs/`. JSON parameter and benchmark card files are read/written alongside the script. Note that all cost values use **normalized dimensionless units** (no fabricated vendor USD quotes).
