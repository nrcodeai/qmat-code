# Volume I Code — Foundations & Qubit Architectures (Ch. 1–11)

Executable simulation scripts accompanying **Q-MAT Volume I**: *Foundations: Materials, Quantum Physics, and Qubit Architectures*.

## Files
| File | Chapter / Project | Description |
| :--- | :--- | :--- |
| `ch01_quantum_intro.py` | Ch. 1 | Error-budget & Landauer tables (pure NumPy core; optional Qiskit mode) |
| `ch02_math_foundations.py` | Ch. 2 | Pure-NumPy mini quantum simulator & linear-algebra verifier |
| `ch03_qm_for_engineers.py` | Ch. 3 | 1D tunneling, harmonic oscillator, Rabi/Ramsey/echo Lindblad solver |
| `ch04_semiconductor_physics.py` | Ch. 4 | Diamond lattice, carrier freeze-out, MOS band bending |
| `ch05_solid_state_physics.py` | Ch. 5 | Brillouin zone, tight-binding, DOS dimensionality, convex-hull stability |
| `ch06_material_properties.py` | Ch. 6 | Cryogenic engineering material properties & Ashby selection |
| `ch07_spin_qubits.py` | Ch. 7 / **P7** | Semiconductor spin-qubit double quantum dot simulator |
| `ch08_superconducting_qubits.py` | Ch. 8 | Transmon energy spectrum & anharmonicity |
| `ch09_photonic_qubits.py` | Ch. 9 | Photonic qubit & linear-optical interferometer modeling |
| `ch10_atomic_qubits.py` | Ch. 10 | Paul-trap & Rydberg blockade atomic-qubit simulations |
| `ch11_mcda_selector.py` | Ch. 11 / **P18** | Auditable MCDA / TOPSIS architecture selector with Monte Carlo rank stability |
| `ch11_mcda_raw_metrics_template.csv` | Ch. 11 / **P18** | Starter CSV template for raw metrics, SI units, uncertainty, and provenance tags |

## How to Run
```bash
python code/vol1/ch11_mcda_selector.py
```
Plots are saved to `code/vol1/outputs/`.
