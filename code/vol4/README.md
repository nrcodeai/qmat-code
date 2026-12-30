# Volume IV Code — Prototypes, Economics & Synthesis (Ch. 1–9)

Executable simulation scripts and JSON artifacts accompanying **Q-MAT Volume IV**: *Systems: Prototypes, Economics, Reliability, and Commercialization*.

> Filenames follow Volume IV's per-volume 1-based numbering (`ch01`–`ch09`).

## Files
| File | Vol. IV Ch. / Project | Description |
| :--- | :--- | :--- |
| `ch01_prototype_yield.py` | Ch. 1 / **P15** | Multi-qubit prototype yield & staged-gate modeling |
| `ch02_cost_calculator.py` | Ch. 2 / **P14** | Parametric logical-qubit cost & TCO calculator |
| `ch03_ai_cost_sobol.py` | Ch. 3 | Sobol global sensitivity & Bayesian cost optimization |
| `ch04_reliability_weibull.py` | Ch. 4 | Weibull survival & dilution-refrigerator availability |
| `ch05_research_power_doe.py` | Ch. 5 | Statistical power & DoE sample-size analysis |
| `ch06_fair_audit_demo.py` | Ch. 6 | FAIR data & false-discovery-rate (FDR) control demo |
| `ch07_rd_lab_cpm_runway.py` | Ch. 7 | R&D lab CPM launch schedule & burn-rate runway |
| `ch08_ftqc_wright_scaling.py` | Ch. 8 | Wright's-law learning curve & FTQC iso-cost contours |
| `ch09_synthesis_cost_cascade.py` | Ch. 9 / **P19** | End-to-end cost-cascade Monte Carlo & Benchmark Card generator |
| `ch09_cascade_params.json` | Ch. 9 / **P19** | Provenance-tagged normalized input parameters |
| `ch09_benchmark_card.json` | Ch. 9 / **P19** | Generated Q-MAT Benchmark Card output |

## How to Run
```bash
python code/vol4/ch09_synthesis_cost_cascade.py
```
Plots are saved to `code/vol4/outputs/`. JSON parameter and benchmark card files are read/written alongside the script. Note that all cost values use **normalized dimensionless units** (no fabricated vendor USD quotes).
