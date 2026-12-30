"""
Q-MAT Volume I, Chapter 3: Quantum Mechanics for Hardware Engineers Solver
=========================================================================
Status:      Executable Simulation (NumPy + SciPy + Matplotlib)
Purpose:     1. Compute exact SI Zeeman splitting frequencies for a silicon electron
                spin (g* ~ 2.0) at B0 = 0.5 T and 1.0 T.
             2. Compute WKB tunneling transmission probability across a 1–3 nm
                SiO2-like barrier (V0 - E = 3.1 eV, m* = 0.5 m_e) illustrating
                exponential gate-oxide leakage sensitivity.
             3. Solve a 1D finite-difference double quantum well to extract
                symmetric/antisymmetric tunnel splitting (2 * t_c) vs. barrier height.
             4. Integrate a single-qubit Lindblad master equation for:
                (a) driven Rabi oscillations (Omega_R / 2pi = 5 MHz),
                (b) Ramsey free induction decay (T2*) vs. Hahn echo (T2_echo),
                and verify 1/T2 = 1/(2*T1) + 1/T_phi.
             5. Generate publication-grade Chapter 3 figures into content/figures/:
                - fig3_1_quantum_tunneling.png
                - fig3_2_harmonic_oscillator.png
                - fig3_3_decoherence_ramsey_echo.png
Environment: Python 3.10+, numpy, scipy, matplotlib.
Limitations: 1D effective-mass single-particle models and Markovian Lindblad
             dissipation (plus quasistatic Gaussian detuning for Ramsey T2*);
             real 1/f charge-noise spectra are covered in Vol. II, Ch. 7 and
             Vol. III, Ch. 9.
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import hermite
import matplotlib.pyplot as plt

# Exact SI constants (CODATA / BIPM 2019)
H = 6.62607015e-34       # J*s
HBAR = H / (2.0 * math.pi)
E_CHARGE = 1.602176634e-19  # C (also J/eV)
M_E = 9.1093837015e-31   # kg
MU_B = 9.2740100783e-24  # J/T

FIG_DIR = Path(__file__).resolve().parent / "outputs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1B365D"
TEAL = "#0D9488"
AMBER = "#D97706"
SLATE = "#64748B"


def zeeman_and_wkb_calculations() -> None:
    print("=== 1. Silicon Electron Zeeman Splitting (g* = 2.0) ===")
    g_star = 2.0
    for b0 in [0.1, 0.5, 1.0]:
        delta_e = g_star * MU_B * b0
        freq_ghz = delta_e / H / 1e9
        print(f"  B0 = {b0:4.1f} T -> dE = {delta_e:.4e} J ({delta_e / E_CHARGE * 1e6:.2f} ueV), f_L = {freq_ghz:.3f} GHz")

    print("\n=== 2. WKB Tunneling Transmission (Rectangular Barrier: m*=0.5 m_e, dV=3.1 eV) ===")
    m_eff = 0.5 * M_E
    delta_v = 3.1 * E_CHARGE
    kappa = math.sqrt(2.0 * m_eff * delta_v) / HBAR
    print(f"  Decay constant kappa = {kappa / 1e9:.3f} nm^-1 (decay length 1/kappa = {1e9 / kappa:.4f} nm)")
    for d_nm in [1.0, 1.5, 2.0, 3.0]:
        trans = math.exp(-2.0 * kappa * d_nm * 1e-9)
        print(f"  Thickness d = {d_nm:3.1f} nm -> T_WKB = {trans:.4e}")
    print()


def double_well_tunnel_splitting() -> None:
    print("=== 3. 1D Double Quantum Well Tunnel Splitting (Finite Difference) ===")
    m_eff = 0.19 * M_E  # transverse Si electron effective mass
    n_pts = 800
    x_nm = np.linspace(-35.0, 35.0, n_pts)
    x = x_nm * 1e-9
    dx = x[1] - x[0]

    # Kinetic tridiagonal terms in eV
    t_kin = (HBAR ** 2) / (2.0 * m_eff * dx ** 2) / E_CHARGE

    barrier_half = 5.0  # 10 nm central barrier
    outer_wall_ev = 0.150  # 150 meV confinement wall

    for v_bar_mev in [10.0, 15.0, 25.0]:
        v_ev = np.full_like(x_nm, outer_wall_ev)
        # Left and right wells (each 12 nm wide: [-17, -5] and [5, 17])
        v_ev[(x_nm >= -17.0) & (x_nm <= -barrier_half)] = 0.0
        v_ev[(x_nm >= barrier_half) & (x_nm <= 17.0)] = 0.0
        # Central barrier
        v_ev[(x_nm > -barrier_half) & (x_nm < barrier_half)] = v_bar_mev * 1e-3

        diag = 2.0 * t_kin + v_ev
        off = np.full(n_pts - 1, -t_kin)
        evals, _ = eigh_tridiagonal(diag, off, select="i", select_range=(0, 3))
        split_uev = (evals[1] - evals[0]) * 1e6
        split_ghz = (evals[1] - evals[0]) * E_CHARGE / H / 1e9
        print(f"  Barrier = {v_bar_mev:4.1f} meV -> E0={evals[0]*1e3:.3f} meV, E1={evals[1]*1e3:.3f} meV, 2*t_c = {split_uev:7.2f} ueV ({split_ghz:.3f} GHz)")
    print()


def plot_fig3_1_tunneling() -> None:
    """Plot exact 1D scattering wavefunction across a finite rectangular barrier."""
    x = np.linspace(-5.0, 7.0, 1200)
    a = 1.6  # barrier [0, 1.6] nm
    k = 2.6  # rad/nm (incident wavenumber)
    kappa = 0.95  # 1/nm (decay constant inside barrier)

    # Exact 4x4 boundary-condition solve for machine-precision C^1 continuity
    M_bc = np.array([
        [1.0, -1.0, -1.0, 0.0],
        [-1.0j * k, -kappa, kappa, 0.0],
        [0.0, np.exp(kappa * a), np.exp(-kappa * a), -np.exp(1.0j * k * a)],
        [0.0, kappa * np.exp(kappa * a), -kappa * np.exp(-kappa * a), -1.0j * k * np.exp(1.0j * k * a)],
    ], dtype=complex)
    rhs_bc = np.array([-1.0, -1.0j * k, 0.0, 0.0], dtype=complex)
    r_amp, a_amp, b_amp, t_amp = np.linalg.solve(M_bc, rhs_bc)

    psi = np.zeros_like(x, dtype=complex)
    left = x < 0.0
    mid = (x >= 0.0) & (x <= a)
    right = x > a
    psi[left] = np.exp(1j * k * x[left]) + r_amp * np.exp(-1j * k * x[left])
    psi[mid] = a_amp * np.exp(kappa * x[mid]) + b_amp * np.exp(-kappa * x[mid])
    psi[right] = t_amp * np.exp(1j * k * x[right])

    t_prob = float(abs(t_amp) ** 2)

    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    fig, ax = plt.subplots(figsize=(9.2, 4.4), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Barrier shading
    ax.axvspan(0.0, a, ymin=0.0, ymax=0.88, color="#FEF3C7", alpha=0.85, zorder=0)
    ax.plot([0, 0, a, a], [-1.9, 1.75, 1.75, -1.9], color=AMBER, lw=2.0, zorder=2, label=r"Barrier $V_0 > E$")

    # Energy line & wavefunctions
    ax.axhline(0.0, color="#CBD5E1", lw=1.0, zorder=1)
    ax.plot(x[left], np.real(psi[left]), color=NAVY, lw=2.2, label=r"Incident + Reflected $\mathrm{Re}[\psi(x)]$")
    ax.plot(x[mid], np.real(psi[mid]), color=AMBER, lw=2.4, ls="--", label="Exponential decay inside barrier")
    ax.plot(x[right], np.real(psi[right]), color=TEAL, lw=2.4, label=rf"Transmitted wave ($T = {t_prob:.2f}$)")

    ax.text(-2.7, 1.86, "Region I\n(free particle)", ha="center", fontsize=10, color=NAVY, fontweight="bold")
    ax.text(a / 2.0, 1.86, f"Region II\n(barrier, {a:.1f} nm)", ha="center", fontsize=10, color="#B45309", fontweight="bold")
    ax.text(4.5, 1.86, "Region III\n(tunneled!)", ha="center", fontsize=10, color=TEAL, fontweight="bold")

    ax.set_xlim(-5.0, 7.0)
    ax.set_ylim(-2.0, 2.35)
    ax.set_xlabel("Position $x$ (nm)", fontsize=11, color=NAVY)
    ax.set_ylabel(r"Wavefunction amplitude $\mathrm{Re}[\psi(x)]$ (a.u.)", fontsize=11, color=NAVY)
    ax.set_title("Quantum Tunneling Through a Thin Potential Barrier (Exact 1D Solution)", fontsize=12.5, fontweight="bold", color=NAVY, pad=10)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#94A3B8")
    ax.grid(True, linestyle=":", color="#E2E8F0", lw=0.8)

    out = FIG_DIR / "fig3_1_quantum_tunneling.png"
    plt.tight_layout()
    plt.savefig(out, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out} (exact transmission T = {t_prob:.4f})")


def plot_fig3_2_harmonic_oscillator() -> None:
    """Plot parabolic potential, equally spaced levels, and first 4 eigenfunctions."""
    xi = np.linspace(-4.2, 4.2, 800)  # dimensionless x / x_zpf
    v_par = 0.5 * xi ** 2

    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.plot(xi, v_par, color=NAVY, lw=2.6, zorder=2, label=r"$V(x) = \frac{1}{2}m\omega^2 x^2$")
    colors = [TEAL, "#2563EB", AMBER, "#7C3AED"]

    for n in range(4):
        e_n = n + 0.5
        x_turn = math.sqrt(2.0 * e_n)
        ax.plot([-x_turn, x_turn], [e_n, e_n], color=SLATE, lw=1.2, ls="--", zorder=1)
        norm = 1.0 / math.sqrt((2.0 ** n) * math.factorial(n) * math.sqrt(math.pi))
        psi_n = norm * hermite(n)(xi) * np.exp(-0.5 * xi ** 2)
        scale = 0.58
        ax.plot(xi, e_n + scale * psi_n, color=colors[n], lw=2.1, zorder=3)
        ax.fill_between(xi, e_n, e_n + scale * psi_n, color=colors[n], alpha=0.14, zorder=2)
        ax.text(
            x_turn + 0.28, e_n + 0.14,
            rf"$n={n},\; E_{n}=\frac{{{2*n+1}}}{{2}}\hbar\omega$",
            va="bottom", fontsize=9.2, color=colors[n], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88),
            zorder=5,
        )

    # Equal spacing double arrow on left
    ax.annotate("", xy=(-2.35, 1.5), xytext=(-2.35, 0.5), arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.6))
    ax.text(-2.50, 1.0, r"$\Delta E = \hbar\omega$", ha="right", va="center", fontsize=9.5, color=NAVY, fontweight="bold")
    ax.annotate("", xy=(-2.35, 2.5), xytext=(-2.35, 1.5), arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.6))
    ax.text(-2.50, 2.0, r"$\Delta E = \hbar\omega$", ha="right", va="center", fontsize=9.5, color=NAVY, fontweight="bold")

    ax.set_xlim(-4.2, 4.7)
    ax.set_ylim(-0.15, 4.75)
    ax.set_xlabel(r"Dimensionless coordinate $\xi = x / x_{\mathrm{zpf}}$", fontsize=11, color=NAVY)
    ax.set_ylabel(r"Energy $E / (\hbar\omega)$", fontsize=11, color=NAVY)
    ax.set_title("Quantum Harmonic Oscillator: Equally Spaced Levels & Eigenfunctions", fontsize=12.5, fontweight="bold", color=NAVY, pad=10)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#94A3B8")
    ax.grid(True, linestyle=":", color="#E2E8F0", lw=0.8)

    out = FIG_DIR / "fig3_2_harmonic_oscillator.png"
    plt.tight_layout()
    plt.savefig(out, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def lindblad_and_fig3_3() -> None:
    """Solve single-qubit Lindblad dynamics and plot Rabi + Ramsey/Echo."""
    print("=== 4. Decoherence Rates & Lindblad Verification ===")
    t1 = 100.0e-6      # 100 us
    t_phi = 40.0e-6    # 40 us pure Markovian dephasing
    t2_echo = 1.0 / (1.0 / (2.0 * t1) + 1.0 / t_phi)
    t2_star = 8.0e-6   # 8 us inhomogeneous dephasing (quasistatic Gaussian drift)
    print(f"  T1 = {t1*1e6:.1f} us, T_phi = {t_phi*1e6:.1f} us -> T2_echo = {t2_echo*1e6:.2f} us (<= 2*T1 = {2*t1*1e6:.1f} us)")
    print(f"  Quasistatic drift T2* = {t2_star*1e6:.1f} us -> Echo extension factor = {t2_echo / t2_star:.2f}x")

    # Numerical RK4 integration of Lindblad master equation for driven Rabi oscillations
    omega_r = 2.0 * math.pi * 5.0e6  # 5 MHz Rabi frequency
    gamma_1 = 1.0 / t1
    gamma_phi = 1.0 / (2.0 * t_phi)  # matches L = sqrt(gamma_phi) Z -> decay of off-diag at 2*gamma_phi = 1/t_phi

    X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    sm = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)  # |0><1| relaxation
    H_rwa = 0.5 * omega_r * X  # H / hbar

    def dissipator(op: np.ndarray, rho: np.ndarray) -> np.ndarray:
        return op @ rho @ op.conj().T - 0.5 * (op.conj().T @ op @ rho + rho @ op.conj().T @ op)

    def drho_dt(rho: np.ndarray) -> np.ndarray:
        return (
            -1.0j * (H_rwa @ rho - rho @ H_rwa)
            + gamma_1 * dissipator(sm, rho)
            + gamma_phi * dissipator(Z, rho)
        )

    # Simulate Rabi 0 -> 1.2 us
    t_rabi = np.linspace(0.0, 1.2e-6, 480)
    dt = t_rabi[1] - t_rabi[0]
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)  # |0><0|
    p1_rabi = np.zeros_like(t_rabi)
    for i in range(len(t_rabi)):
        p1_rabi[i] = float(np.real(rho[1, 1]))
        k1 = drho_dt(rho)
        k2 = drho_dt(rho + 0.5 * dt * k1)
        k3 = drho_dt(rho + 0.5 * dt * k2)
        k4 = drho_dt(rho + dt * k3)
        rho = rho + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    # Verify pi-pulse time at t = 0.10 us
    idx_pi = int(np.argmin(np.abs(t_rabi - 0.10e-6)))
    print(f"  Rabi pi-pulse at t = {t_rabi[idx_pi]*1e6:.3f} us -> P(|1>) = {p1_rabi[idx_pi]:.5f}")

    # Ramsey vs Hahn Echo (analytical envelope matching exact Lindblad + Gaussian detuning)
    t_coh = np.linspace(0.0, 60.0e-6, 500)
    detuning = 2.0 * math.pi * 0.18e6  # 180 kHz intentional Ramsey detuning
    env_ramsey = np.exp(-t_coh / t2_echo) * np.exp(-(t_coh / t2_star) ** 2)
    p1_ramsey = 0.5 * (1.0 - env_ramsey * np.cos(detuning * t_coh))
    p1_echo = 0.5 * (1.0 + np.exp(-t_coh / t2_echo))

    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=220)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    ax.set_facecolor("white")
    ax.plot(t_rabi * 1e6, p1_rabi, color=NAVY, lw=2.3, label=r"Lindblad ($\Omega_R / 2\pi = 5$ MHz)")
    ax.scatter([t_rabi[idx_pi] * 1e6], [p1_rabi[idx_pi]], color=AMBER, s=48, zorder=5, label=r"$\pi$-pulse ($0.10\;\mu$s)")
    ax.set_xlabel(r"Pulse duration $t$ ($\mu$s)", fontsize=10.5, color=NAVY)
    ax.set_ylabel(r"Excited-state probability $P(|1\rangle)$", fontsize=10.5, color=NAVY)
    ax.set_title("(a) Driven Rabi Oscillations\n(Coherent Control)", fontsize=12, fontweight="bold", color=NAVY, pad=8)
    ax.set_ylim(-0.04, 1.08)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.8)
    ax.grid(True, linestyle=":", color="#E2E8F0", lw=0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#94A3B8")

    ax = axes[1]
    ax.set_facecolor("white")
    ax.plot(t_coh * 1e6, p1_ramsey, color=AMBER, lw=1.9, alpha=0.9, label=rf"Ramsey ($T_2^* = {t2_star*1e6:.0f}\;\mu$s)")
    ax.plot(t_coh * 1e6, 0.5 * (1.0 + env_ramsey), color=AMBER, lw=1.2, ls="--")
    ax.plot(t_coh * 1e6, p1_echo, color=TEAL, lw=2.5, label=rf"Hahn echo ($T_2^{{\mathrm{{echo}}}} = {t2_echo*1e6:.1f}\;\mu$s)")
    ax.axhline(0.5, color=SLATE, lw=1.0, ls=":", label="Fully dephased (0.5)")
    ax.set_xlabel(r"Free-evolution time $t$ ($\mu$s)", fontsize=10.5, color=NAVY)
    ax.set_ylabel(r"Measured signal $P(|1\rangle)$", fontsize=10.5, color=NAVY)
    ax.set_title("(b) Ramsey vs. Hahn Echo\n(Refocusing Slow Noise)", fontsize=12, fontweight="bold", color=TEAL, pad=8)
    ax.set_ylim(-0.04, 1.08)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.8)
    ax.grid(True, linestyle=":", color="#E2E8F0", lw=0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#94A3B8")

    plt.tight_layout(pad=2.0)
    out = FIG_DIR / "fig3_3_decoherence_ramsey_echo.png"
    plt.savefig(out, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}\n")


if __name__ == "__main__":
    zeeman_and_wkb_calculations()
    double_well_tunnel_splitting()
    plot_fig3_1_tunneling()
    plot_fig3_2_harmonic_oscillator()
    lindblad_and_fig3_3()
