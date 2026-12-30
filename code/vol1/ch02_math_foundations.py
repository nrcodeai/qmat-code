"""
Q-MAT Volume I, Chapter 2: Pure-NumPy Mini Quantum Simulator & Math Verifier
=============================================================================
Status:      Executable Simulation (no Qiskit required — pure NumPy!)
Purpose:     1. Verify complex polar/rectangular conversion and Euler's identity.
             2. Verify Dirac inner/outer products, Pauli matrices, commutators,
                and the spectral theorem on a 2x2 Hermitian Hamiltonian.
             3. Construct single-qubit rotation unitaries R_x, R_y, R_z via
                exact matrix exponentials and verify U^dagger U = I.
             4. Verify tensor products, Bell-state Schmidt decomposition, and
                partial trace Tr_B(|Phi+><Phi+|) = I/2.
             5. Simulate density-matrix evolution under depolarizing, amplitude-
                damping (T1 relaxation), and phase-damping (T_phi dephasing)
                channels, printing Bloch vector length |r| and purity Tr(rho^2).
             6. Sample finite-shot measurement mean and standard error (CLT check).
Environment: Python 3.10+, numpy (required).
Limitations: Idealized discrete Kraus noise channels on 1–2 qubits only;
             continuous-time Lindblad dynamics are introduced in Chapter 3.
"""

from __future__ import annotations

import math
import numpy as np


# Fundamental basis states and Pauli matrices
KET0 = np.array([1.0, 0.0], dtype=complex)
KET1 = np.array([0.0, 1.0], dtype=complex)
I2 = np.eye(2, dtype=complex)
X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
H = (1.0 / math.sqrt(2.0)) * np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex)
CNOT = np.array(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
    dtype=complex,
)


def bloch_vector(rho: np.ndarray) -> np.ndarray:
    """Return (rx, ry, rz) = (Tr(rho X), Tr(rho Y), Tr(rho Z))."""
    return np.array([
        np.real(np.trace(rho @ X)),
        np.real(np.trace(rho @ Y)),
        np.real(np.trace(rho @ Z)),
    ])


def purity(rho: np.ndarray) -> float:
    return float(np.real(np.trace(rho @ rho)))


def partial_trace_B(rho_ab: np.ndarray) -> np.ndarray:
    """Trace out second qubit B from a 4x4 two-qubit density matrix."""
    return np.einsum("aibi->ab", rho_ab.reshape(2, 2, 2, 2))


def rotation_pauli(pauli: np.ndarray, theta: float) -> np.ndarray:
    """Exact matrix exponential exp(-i theta/2 P) = cos(theta/2) I - i sin(theta/2) P."""
    return math.cos(theta / 2.0) * I2 - 1.0j * math.sin(theta / 2.0) * pauli


def section_1_complex_and_operators() -> None:
    print("=== 1. Complex Numbers & Spectral Decomposition ===")
    z = 3.0 + 4.0j
    r, phi = abs(z), math.atan2(z.imag, z.real)
    print(f"  z = 3 + 4i -> r = {r:.4f}, phi = {phi:.4f} rad ({math.degrees(phi):.2f} deg)")
    print(f"  e^(i*pi) + 1 = {np.exp(1j * math.pi) + 1:.2e} (Euler identity)")

    # Commutator [X, Y] = 2i Z
    comm_xy = X @ Y - Y @ X
    print(f"  ||[X, Y] - 2iZ|| = {np.linalg.norm(comm_xy - 2j * Z):.2e}")

    # Hermitian matrix H_toy = [[1, 1 - i], [1 + i, 2]] -> real eigenvalues
    H_toy = np.array([[1.0, 1.0 - 1.0j], [1.0 + 1.0j, 2.0]], dtype=complex)
    evals, evecs = np.linalg.eigh(H_toy)
    reconstructed = sum(lam * np.outer(v, v.conj()) for lam, v in zip(evals, evecs.T))
    print(f"  H_toy eigenvalues: [{evals[0]:.4f}, {evals[1]:.4f}]")
    print(f"  Spectral reconstruction error: {np.linalg.norm(H_toy - reconstructed):.2e}")
    print(f"  Note: det={np.linalg.det(H_toy).real:.4f}, tr={np.trace(H_toy).real:.4f}, sum(evals)={evals.sum():.4f}")

    # Unitary rotation check: R_x(pi/2) |0> -> (|0> - i|1>)/sqrt(2) = |-i>
    rx = rotation_pauli(X, math.pi / 2.0)
    psi_rot = rx @ KET0
    print(f"  ||R_x(pi/2)^dagger R_x(pi/2) - I|| = {np.linalg.norm(rx.conj().T @ rx - I2):.2e}")
    print(f"  R_x(pi/2)|0> = [{psi_rot[0]:.4f}, {psi_rot[1]:.4f}] (Bloch r={np.round(bloch_vector(np.outer(psi_rot, psi_rot.conj())), 4)})")
    print()


def section_2_entanglement_and_partial_trace() -> None:
    print("=== 2. Tensor Products, Partial Trace & Mixed States ===")
    # Product state |+0>
    ket_plus = H @ KET0
    psi_prod = np.kron(ket_plus, KET0)
    rho_prod = np.outer(psi_prod, psi_prod.conj())
    rho_prod_a = partial_trace_B(rho_prod)
    print(f"  Separable |+0>: reduced Tr_B purity Tr(rho_A^2) = {purity(rho_prod_a):.4f} (still pure!)")

    # Entangled Bell state |Phi+>
    psi_bell = CNOT @ np.kron(H, I2) @ np.kron(KET0, KET0)
    rho_bell = np.outer(psi_bell, psi_bell.conj())
    rho_bell_a = partial_trace_B(rho_bell)
    print(f"  Entangled |Phi+>: full purity Tr(rho_AB^2) = {purity(rho_bell):.4f}")
    print(f"  Entangled |Phi+>: reduced Tr_B purity Tr(rho_A^2) = {purity(rho_bell_a):.4f} (maximally mixed I/2!)")
    print(f"  Reduced Bloch vector r_A = {np.round(bloch_vector(rho_bell_a), 4)}")
    print()


def apply_depolarizing(rho: np.ndarray, p: float) -> np.ndarray:
    """E(rho) = (1 - p) rho + (p/3)(X rho X + Y rho Y + Z rho Z)."""
    return (1.0 - p) * rho + (p / 3.0) * (X @ rho @ X + Y @ rho @ Y + Z @ rho @ Z)


def apply_amplitude_damping(rho: np.ndarray, gamma: float) -> np.ndarray:
    """Energy relaxation |1> -> |0> (T1 process)."""
    k0 = np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - gamma)]], dtype=complex)
    k1 = np.array([[0.0, math.sqrt(gamma)], [0.0, 0.0]], dtype=complex)
    return k0 @ rho @ k0.conj().T + k1 @ rho @ k1.conj().T


def apply_phase_damping(rho: np.ndarray, lam: float) -> np.ndarray:
    """Pure dephasing (T_phi process): shrinks off-diagonals while preserving populations."""
    k0 = np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - lam)]], dtype=complex)
    k1 = np.array([[0.0, 0.0], [0.0, math.sqrt(lam)]], dtype=complex)
    return k0 @ rho @ k0.conj().T + k1 @ rho @ k1.conj().T


def section_3_noise_channels() -> None:
    print("=== 3. Density-Matrix Noise Channels (Starting from |+>) ===")
    ket_plus = H @ KET0
    rho_plus = np.outer(ket_plus, ket_plus.conj())
    for name, fn, param in [
        ("Ideal |+>", lambda r: r, 0.0),
        ("Depolarizing (p=0.30)", lambda r: apply_depolarizing(r, 0.30), 0.30),
        ("Phase damping (lam=0.50)", lambda r: apply_phase_damping(r, 0.50), 0.50),
        ("Amplitude damping (gam=0.50)", lambda r: apply_amplitude_damping(r, 0.50), 0.50),
    ]:
        out = fn(rho_plus)
        rvec = bloch_vector(out)
        print(f"  {name:30s}: r={np.round(rvec, 4)}, |r|={np.linalg.norm(rvec):.4f}, Tr(rho^2)={purity(out):.4f}, Tr(rho)={np.real(np.trace(out)):.4f}")

    # Verify expectation value & variance of X on rotated state |psi> = R_y(pi/3)|0>
    psi_exp = rotation_pauli(Y, math.pi / 3.0) @ KET0
    exp_x = float(np.real(np.vdot(psi_exp, X @ psi_exp)))
    var_x = float(np.real(np.vdot(psi_exp, (X @ X) @ psi_exp))) - exp_x ** 2
    print(f"\n  Observables on R_y(pi/3)|0>: <X> = {exp_x:.4f} (sin pi/3={math.sin(math.pi/3):.4f}), Var(X) = {var_x:.4f}")
    print()


def section_4_probability_clt(seed: int = 2026) -> None:
    print("=== 4. Shot-Noise Statistics & CLT Check (Seed=2026, P(0)=0.25) ===")
    rng = np.random.default_rng(seed)
    p0 = 0.25
    for n in [100, 1000, 10000]:
        trials = rng.binomial(n, p0, size=500) / n
        print(f"  N={n:5d}: empirical mean={trials.mean():.4f}, empirical std={trials.std():.4f}, theory std={math.sqrt(p0*(1-p0)/n):.4f}")


if __name__ == "__main__":
    section_1_complex_and_operators()
    section_2_entanglement_and_partial_trace()
    section_3_noise_channels()
    section_4_probability_clt()
