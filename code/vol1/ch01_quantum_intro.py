"""
Q-MAT Volume I, Chapter 1: Executable Quantum Computing & Error-Budget Simulation
================================================================================
Status:      Executable Simulation (dual mode: pure NumPy core + optional Qiskit)
Purpose:     1. Compute exact SI Landauer minimum erasure energy at 300 K, 4 K, 20 mK.
             2. Construct |+>, Bell state |Phi+>, and a 3-qubit bit-flip code in NumPy.
             3. Sample projective measurement shot statistics for N_shots in {100, 1e3, 1e4}.
             4. Evaluate circuit success probability P_succ = (1 - r)^G and minimum
                gate fidelity for G = 1000, P_succ >= 0.50.
             5. Evaluate 3-qubit bit-flip repetition code logical error rate
                p_L = 3 p^2 - 2 p^3 vs physical bit-flip probability p.
             6. Optionally verify the identical circuits in Qiskit if installed.
Environment: Python 3.10+, numpy (required); qiskit (optional).
Outputs:     Printed numerical tables verified directly in the Chapter 1 text.
Limitations: Idealized statevector + independent i.i.d. bit-flip error model only;
             does not model coherent errors, leakage, crosstalk, or correlated bursts.
"""

from __future__ import annotations

import math
import numpy as np

# Exact SI constants (CODATA / BIPM 2019 redefinition)
K_B = 1.380649e-23  # J / K
E_CHARGE = 1.602176634e-19  # J / eV


def landauer_table() -> None:
    print("=== 1. Landauer Minimum Energy Dissipation (E_min = k_B * T * ln 2) ===")
    for label, temp_k in [("Room temp (300 K)", 300.0), ("Cryo-CMOS (4 K)", 4.0), ("MXC stage (20 mK)", 0.020)]:
        e_joule = K_B * temp_k * math.log(2.0)
        e_ev = e_joule / E_CHARGE
        print(f"  {label:20s}: {e_joule:.4e} J  ({e_ev:.4e} eV)")
    print()


def statevector_and_shot_demo(seed: int = 42) -> None:
    rng = np.random.default_rng(seed)

    ket0 = np.array([1.0, 0.0], dtype=complex)
    H = (1.0 / math.sqrt(2.0)) * np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    CNOT = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 1, 0],
        ],
        dtype=complex,
    )

    ket_plus = H @ ket0
    probs_plus = np.abs(ket_plus) ** 2

    psi_bell = CNOT @ np.kron(H, I2) @ np.kron(ket0, ket0)
    probs_bell = np.abs(psi_bell) ** 2
    labels_2q = ["00", "01", "10", "11"]

    print("=== 2. Statevectors (Exact Born Probabilities) ===")
    print(f"  |+>     : P(0)={probs_plus[0]:.4f}, P(1)={probs_plus[1]:.4f}")
    print("  |Phi+>  : " + ", ".join(f"P({lbl})={p:.4f}" for lbl, p in zip(labels_2q, probs_bell)))

    # Verify non-separability via Schmidt rank (singular values of 2x2 amplitude matrix)
    M_bell = psi_bell.reshape(2, 2)
    sv = np.linalg.svd(M_bell, compute_uv=False)
    print(f"  |Phi+> Schmidt values: [{sv[0]:.4f}, {sv[1]:.4f}] (rank = {int(np.sum(sv > 1e-12))} -> entangled)")

    print("\n=== 3. Shot-Noise Convergence on |+> (Seed=42) ===")
    print("  N_shots |  n(0) |  n(1) |  f(0)  | |f(0)-0.5| | Ideal SE 1/(2*sqrt(N))")
    for n_shots in [100, 1000, 10000]:
        counts = rng.multinomial(n_shots, probs_plus)
        f0 = counts[0] / n_shots
        se = 0.5 / math.sqrt(n_shots)
        print(f"  {n_shots:7d} | {counts[0]:5d} | {counts[1]:5d} | {f0:.4f} |   {abs(f0 - 0.5):.4f}   |         {se:.4f}")

    print("\n=== 4. Shot-Noise Sampling on |Phi+> (Seed=42) ===")
    for n_shots in [100, 1000, 10000]:
        counts = rng.multinomial(n_shots, probs_bell)
        summary = ", ".join(f"{lbl}:{c}" for lbl, c in zip(labels_2q, counts))
        print(f"  N={n_shots:5d} -> {summary}")
    print()


def error_budget_and_bitflip_code() -> None:
    print("=== 5. Exponential Circuit Success Probability P_succ = (1 - r)^G ===")
    for g in [100, 1000, 10000]:
        r_max = 1.0 - 0.5 ** (1.0 / g)
        print(f"  G={g:5d} gates -> max error/gate for P_succ>=0.50: r <= {r_max:.4e} (F >= {1.0 - r_max:.6f})")

    print("\n  Sample P_succ at G=1000:")
    for r in [1e-2, 3e-3, 1e-3, 5e-4, 1e-4]:
        print(f"    r={r:.1e} -> P_succ = {(1.0 - r) ** 1000:.6f}")

    print("\n=== 6. Three-Qubit Bit-Flip Repetition Code (p_L = 3p^2 - 2p^3) ===")
    print("    p     |   p_L    | Ratio p / p_L | Helps? (p_L < p)")
    for p in [0.001, 0.01, 0.05, 0.10, 0.25, 0.50, 0.60]:
        p_l = 3.0 * (p ** 2) - 2.0 * (p ** 3)
        ratio = (p / p_l) if p_l > 0 else float("inf")
        print(f"  {p:6.3f}  | {p_l:8.5f} |    {ratio:7.2f}x   | {p_l < p}")

    # Verify exact encoding/decoding projection in 8D Hilbert space for a single X error
    ket0 = np.array([1.0, 0.0], dtype=complex)
    ket1 = np.array([0.0, 1.0], dtype=complex)
    X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    alpha, beta = 0.6, 0.8  # normalized: 0.36 + 0.64 = 1.0
    psi_log = alpha * np.kron(np.kron(ket0, ket0), ket0) + beta * np.kron(np.kron(ket1, ket1), ket1)

    # Apply single bit-flip on qubit 2 (middle qubit)
    err_op = np.kron(np.kron(I2, X), I2)
    psi_err = err_op @ psi_log

    # Syndrome projectors Z1Z2 and Z2Z3
    Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    s12 = float(np.real(np.vdot(psi_err, np.kron(np.kron(Z, Z), I2) @ psi_err)))
    s23 = float(np.real(np.vdot(psi_err, np.kron(np.kron(I2, Z), Z) @ psi_err)))
    psi_rec = err_op @ psi_err  # apply recovery X2
    fidelity = float(abs(np.vdot(psi_log, psi_rec)) ** 2)
    print(f"\n  Single-qubit X2 error check: syndrome (Z1Z2, Z2Z3) = ({s12:+.0f}, {s23:+.0f}), recovery fidelity = {fidelity:.6f}\n")


def optional_qiskit_check() -> None:
    try:
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Statevector
    except ImportError:
        print("=== 7. Optional Qiskit Cross-Check ===")
        print("  Qiskit not installed in this environment; NumPy core verification completed.\n")
        return

    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    sv = Statevector.from_instruction(qc)
    print("=== 7. Optional Qiskit Cross-Check ===")
    print(f"  Qiskit |Phi+> probabilities: {sv.probabilities_dict()}\n")


if __name__ == "__main__":
    landauer_table()
    statevector_and_shot_demo()
    error_budget_and_bitflip_code()
    optional_qiskit_check()
