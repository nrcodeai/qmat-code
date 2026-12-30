# Volume III Code — Hardware Engineering, CAD & Labs (Ch. 24–33 / Vol. III Ch. 1–10)

Executable simulation scripts accompanying **Q-MAT Volume III**: *Engineering: Fabrication, Cryogenics, CAD, and Research Laboratories*.

> Original filenames preserve Volume III's local 1-based numbering (`ch01`–`ch10`), corresponding to series chapters 24–33.

## Files
| File | Vol. III Ch. / Project | Description |
| :--- | :--- | :--- |
| `ch01_processor_design.py` | Ch. 1 (Ser. 24) / **P13** | Rent's-rule terminal scaling & FDM readout spacing |
| `ch02_fabrication_yield.py` | Ch. 2 (Ser. 25) | Poisson/Murphy/negative-binomial yield & Rayleigh CD scaling |
| `ch03_cryogenic_systems.py` | Ch. 3 (Ser. 26) / **P12** | Dilution-refrigerator cooling power & thermal-load model |
| `ch04_cryo_cmos_control.py` | Ch. 4 (Ser. 27) / **P12** | Cryo-CMOS power & multiplexing budget |
| `ch05_packaging_interconnects.py` | Ch. 5 (Ser. 28) | Package cavity box modes & wire-bond reactance |
| `ch06_processor_integration.py` | Ch. 6 (Ser. 29) | Calibration DAG & timing-jitter budget |
| `ch07_prototype_cad_studio.py` | Ch. 7 (Ser. 30) / **P16** | Prototype qubit-processor CAD studio floorplan & metrics |
| `ch08_material_metrology.py` | Ch. 8 (Ser. 31) | XRD Bragg shift & Scherrer crystallite broadening |
| `ch09_device_characterization.py` | Ch. 9 (Ser. 32) | Ramsey $T_2^*$ & Clifford randomized-benchmarking fitting |
| `ch10_tiered_lab_planner.py` | Ch. 10 (Ser. 33) / **P17** | Tiered lab capability & O₂-depletion safety calculations |

## How to Run
```bash
python code/vol3/ch03_cryogenic_systems.py
```
Plots are saved to `code/vol3/outputs/`.
