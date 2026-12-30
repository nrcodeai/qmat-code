"""
Q-MAT Volume I, Chapter 5: Solid-State Physics & Materials Science Solver
==========================================================================
Status:      Executable Simulation (NumPy + SciPy + Matplotlib)
Purpose:     1. Verify exact FCC primitive lattice -> BCC reciprocal lattice
                vectors via a_i . b_j = 2*pi*delta_ij (for Si, a0 = 0.5431 nm).
             2. Compute 2D density of states g_2D = m* / (pi * hbar^2) for Si
                (transverse m*=0.19 m_e, valley degeneracy g_v=2) and GaAs
                (m*=0.067 m_e, g_v=1) quantum wells.
             3. Compute BCS superconducting gap 2*Delta(0) = 3.52 * k_B * T_c
                and pair-breaking frequency f_gap = 2*Delta(0)/h for Al (1.2 K),
                Ta (4.48 K), and Nb (9.25 K) [standard textbook reference T_c].
             4. Verify resonator quality-factor ceiling Q_i <= 1 / tan(delta)
                across typical dielectric loss tangents (1e-3 to 1e-7).
             5. Compute exact convex-hull decomposition & E_hull for a toy binary
                phase diagram.
             6. Generate three publication-grade PNG figures into content/figures/:
                - fig5_1_brillouin_and_tight_binding.png
                - fig5_2_dos_dimensionality.png
                - fig5_3_bcs_gap_and_convex_hull.png
Environment: Python 3.10+, numpy, scipy, matplotlib.
Limitations: Uses weak-coupling BCS relation (3.52 k_B T_c), single-band
             tight-binding model, and illustrative toy binary convex hull
             (not real DFT energies; DFT hulls are computed in Vol. II, Ch. 9).
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

# Exact SI constants (CODATA / BIPM 2019)
H = 6.62607015e-34          # J*s
HBAR = H / (2.0 * math.pi)
K_B = 1.380649e-23          # J/K
E_CHARGE = 1.602176634e-19  # C (also J/eV)
M_E = 9.1093837015e-31      # kg

A0_SI = 0.5431e-9           # m

FIG_DIR = Path(__file__).resolve().parent / "outputs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1B365D"
TEAL = "#0D9488"
AMBER = "#D97706"
SLATE = "#64748B"


def reciprocal_lattice_check() -> None:
    print("=== 1. FCC Real-Space -> BCC Reciprocal-Space Check (Si, a0=0.5431 nm) ===")
    a1 = (A0_SI / 2.0) * np.array([0.0, 1.0, 1.0])
    a2 = (A0_SI / 2.0) * np.array([1.0, 0.0, 1.0])
    a3 = (A0_SI / 2.0) * np.array([1.0, 1.0, 0.0])

    vol = float(np.dot(a1, np.cross(a2, a3)))
    b1 = (2.0 * math.pi / vol) * np.cross(a2, a3)
    b2 = (2.0 * math.pi / vol) * np.cross(a3, a1)
    b3 = (2.0 * math.pi / vol) * np.cross(a1, a2)

    A = np.vstack([a1, a2, a3])
    B = np.vstack([b1, b2, b3])
    ortho_err = np.linalg.norm(A @ B.T - 2.0 * math.pi * np.eye(3))
    print(f"  Primitive cell volume V_prim = {vol*1e30:.3f} A^3 (check a0^3/4 = {(A0_SI**3/4)*1e30:.3f} A^3)")
    print(f"  b1 / (2*pi/a0) = {np.round(b1 / (2*math.pi/A0_SI), 3)}  (BCC primitive vector!)")
    print(f"  b2 / (2*pi/a0) = {np.round(b2 / (2*math.pi/A0_SI), 3)}")
    print(f"  b3 / (2*pi/a0) = {np.round(b3 / (2*math.pi/A0_SI), 3)}")
    print(f"  ||A B^T - 2*pi*I|| = {ortho_err:.2e}\n")


def dos_and_bcs_and_loss() -> None:
    print("=== 2. 2D Density of States (g_2D = g_v * m* / (pi * hbar^2)) ===")
    for name, gv, m_ratio in [("Si (100) quantum well (g_v=2)", 2, 0.19), ("GaAs quantum well (g_v=1)", 1, 0.067)]:
        m_eff = m_ratio * M_E
        g2d_j = gv * m_eff / (math.pi * HBAR ** 2)          # states / (m^2 * J)
        g2d_cm2_ev = g2d_j * E_CHARGE / 1e4                 # states / (cm^2 * eV)
        print(f"  {name:32s}: g_2D = {g2d_cm2_ev:.3e} states/(cm^2*eV)")

    print("\n=== 3. Weak-Coupling BCS Gap (2*Delta(0) = 3.52 * k_B * T_c) ===")
    for mat, tc in [("Al (bulk)", 1.20), ("alpha-Ta (bulk ref)", 4.48), ("Nb (bulk ref)", 9.25)]:
        two_delta_j = 3.52 * K_B * tc
        two_delta_mev = two_delta_j / E_CHARGE * 1e3
        f_gap_ghz = two_delta_j / H / 1e9
        print(f"  {mat:22s}: T_c = {tc:4.2f} K -> 2*Delta(0) = {two_delta_mev:.3f} meV, f_gap = {f_gap_ghz:7.1f} GHz")

    print("\n=== 4. Dielectric Loss Tangent Ceiling (Q_i <= 1 / tan(delta)) ===")
    for td in [1e-3, 1e-4, 1e-5, 1e-6, 1e-7]:
        print(f"  tan(delta) = {td:.0e} -> max Q_i <= {1.0/td:.0e}")

    print("\n=== 5. Toy Binary Convex-Hull Distance E_hull (eV/atom) ===")
    # Stable endpoints A (x=0, E=0), B (x=1, E=0) and stable AB (x=0.5, E=-0.50)
    # Candidate metastable phase A3B at x=0.25 with E=-0.18 eV/atom
    # Hull line between (0, 0) and (0.5, -0.50) at x=0.25 is -0.25 eV/atom
    e_cand = -0.18
    e_hull_line = 0.5 * 0.0 + 0.5 * (-0.50)
    e_above = e_cand - e_hull_line
    print(f"  Candidate at x=0.25: E={e_cand:.2f}, hull={e_hull_line:.2f} -> E_hull = {e_above:+.3f} eV/atom (metastable!)")
    print()


def plot_fig5_1_bands_and_valleys() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5), dpi=220)
    fig.patch.set_facecolor("white")

    # Panel (a): Free-electron parabola vs. 1D nearly-free-electron band gap + tight-binding cosine
    ax = axes[0]
    ax.set_facecolor("white")
    ka = np.linspace(-math.pi, math.pi, 500)
    e_free = (ka / math.pi) ** 2 * 4.0  # scaled in units of t (free-electron reference)
    e_tb = 2.0 - 2.0 * np.cos(ka)       # tight-binding: E(k) = 2t(1 - cos(ka))
    # Upper band (simple 2-band Bragg gap opening at k*a = +-pi)
    u_gap = 0.65
    e_plus = []
    e_minus = []
    for x in ka:
        k_pos = abs(x)
        e1 = (k_pos / math.pi) ** 2 * 4.0
        e2 = ((k_pos - 2.0 * math.pi) / math.pi) ** 2 * 4.0
        avg = 0.5 * (e1 + e2)
        diff = math.sqrt((0.5 * (e1 - e2)) ** 2 + u_gap ** 2)
        e_minus.append(avg - diff)
        e_plus.append(avg + diff)
    e_minus = np.array(e_minus)
    e_plus = np.array(e_plus)

    ax.plot(ka / math.pi, e_free, color=SLATE, lw=1.4, ls=":", label="Free electron ($E \\propto k^2$)")
    ax.plot(ka / math.pi, e_minus, color=NAVY, lw=2.5, label="Lower band (NFE Bragg gap)")
    ax.plot(ka / math.pi, e_plus, color=TEAL, lw=2.5, label="Upper band (NFE Bragg gap)")
    ax.plot(ka / math.pi, e_tb, color=AMBER, lw=1.8, ls="--", label=r"Tight-binding $2t[1-\cos(ka)]$")

    # Highlight bandgap at ka/pi = 1
    ax.axvline(-1.0, color="#CBD5E1", lw=1.0, ls="--")
    ax.axvline(1.0, color="#CBD5E1", lw=1.0, ls="--")
    ax.annotate("", xy=(0.98, 4.0 + u_gap), xytext=(0.98, 4.0 - u_gap), arrowprops=dict(arrowstyle="<->", color="#DC2626", lw=1.6))
    ax.text(0.88, 4.0, r"$E_g = 2|U_G|$", ha="right", va="center", fontsize=8.8, color="#DC2626", fontweight="bold")

    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-0.2, 6.2)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xticklabels([r"$-\pi/a$", r"$-\pi/2a$", r"$\Gamma$", r"$\pi/2a$", r"$+\pi/a$"])
    ax.set_xlabel("Crystal wavevector $k$", fontsize=10.5, color=NAVY)
    ax.set_ylabel("Energy $E$ (arb. units)", fontsize=10.5, color=NAVY)
    ax.set_title("(a) 1D Brillouin Zone, Bandgap & Tight-Binding", fontsize=11.5, fontweight="bold", color=NAVY, pad=8)
    ax.legend(loc="upper center", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.9)
    ax.grid(True, linestyle=":", color="#E2E8F0", lw=0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#94A3B8")

    # Panel (b): Silicon 6-fold Delta valleys in (kx, ky) slice of First Brillouin Zone
    ax = axes[1]
    ax.set_facecolor("white")
    # FBZ square cross-section [-1, 1] in units of 2*pi/a0
    ax.plot([-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1], color=NAVY, lw=1.8, ls="--", label="FBZ boundary ($\\pm 2\\pi/a_0$)")
    ax.axhline(0, color="#CBD5E1", lw=1.0)
    ax.axvline(0, color="#CBD5E1", lw=1.0)

    # 4 in-plane valleys at (+-0.85, 0) and (0, +-0.85) — elongated along k_l (heavy m_l*!)
    for cx, cy, w, h in [
        (0.82, 0.0, 0.30, 0.14),
        (-0.82, 0.0, 0.30, 0.14),
        (0.0, 0.82, 0.14, 0.30),
        (0.0, -0.82, 0.14, 0.30),
    ]:
        ell = Ellipse((cx, cy), w, h, facecolor="#99F6E4", edgecolor=TEAL, lw=2.0, zorder=3)
        ax.add_patch(ell)
    # 2 out-of-plane (+-kz) valleys projected at Gamma
    ell_z = Ellipse((0.0, 0.0), 0.22, 0.22, facecolor="#FEF3C7", edgecolor=AMBER, lw=2.2, zorder=4, label=r"$\pm k_z$ valleys (lowered by (001) strain!)")
    ax.add_patch(ell_z)

    ax.text(0.75, 0.18, r"$+k_x$", ha="center", fontsize=9.0, color=TEAL, fontweight="bold")
    ax.text(-0.75, 0.18, r"$-k_x$", ha="center", fontsize=9.0, color=TEAL, fontweight="bold")
    ax.text(0.18, 0.80, r"$+k_y$", va="center", fontsize=9.0, color=TEAL, fontweight="bold")
    ax.text(0.18, -0.80, r"$-k_y$", va="center", fontsize=9.0, color=TEAL, fontweight="bold")
    ax.text(0.0, -0.22, r"$\pm k_z$ (2x)", ha="center", fontsize=8.8, color="#B45309", fontweight="bold")

    ax.set_xlim(-1.18, 1.18)
    ax.set_ylim(-1.18, 1.18)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$k_x \; (2\pi/a_0)$", fontsize=10.5, color=NAVY)
    ax.set_ylabel(r"$k_y \; (2\pi/a_0)$", fontsize=10.5, color=NAVY)
    ax.set_title("(b) Silicon's 6 Conduction Valleys (001 Slice)", fontsize=11.5, fontweight="bold", color=TEAL, pad=8)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.9)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#94A3B8")

    plt.tight_layout(pad=2.0)
    out = FIG_DIR / "fig5_1_brillouin_and_tight_binding.png"
    plt.savefig(out, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig5_2_dos_dimensionality() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.2), dpi=220)
    fig.patch.set_facecolor("white")

    e = np.linspace(0.0, 4.2, 600)

    # 3D: proportional to sqrt(E)
    ax = axes[0, 0]
    ax.set_facecolor("white")
    g3 = np.sqrt(e)
    ax.plot(e, g3, color=NAVY, lw=2.5)
    ax.fill_between(e, 0, g3, color=NAVY, alpha=0.12)
    ax.set_title(r"3D Bulk Crystal: $g_{3D}(E) \propto E^{1/2}$", fontsize=11, fontweight="bold", color=NAVY)
    ax.set_ylabel("DOS $g(E)$ (a.u.)", fontsize=9.8, color=NAVY)

    # 2D: staircase (quantum well)
    ax = axes[0, 1]
    ax.set_facecolor("white")
    g2 = (e >= 0.8).astype(float) + (e >= 2.0).astype(float) + (e >= 3.2).astype(float)
    ax.plot(e, g2, color=TEAL, lw=2.5)
    ax.fill_between(e, 0, g2, color=TEAL, alpha=0.14)
    ax.set_title(r"2D Quantum Well (Si/SiGe): $g_{2D}(E) =$ step", fontsize=11, fontweight="bold", color=TEAL)

    # 1D: 1/sqrt(E - E_n) van Hove spikes (nanowire)
    ax = axes[1, 0]
    ax.set_facecolor("white")
    g1 = np.zeros_like(e)
    for en in [0.8, 2.0, 3.2]:
        mask = e > en + 0.015
        g1[mask] += 0.55 / np.sqrt(e[mask] - en)
    g1 = np.clip(g1, 0, 3.6)
    ax.plot(e, g1, color=AMBER, lw=2.3)
    ax.fill_between(e, 0, g1, color=AMBER, alpha=0.14)
    ax.set_title(r"1D Nanowire: $g_{1D}(E) \propto (E - E_n)^{-1/2}$", fontsize=11, fontweight="bold", color="#B45309")
    ax.set_xlabel("Energy $E$ (arb. units)", fontsize=9.8, color=NAVY)
    ax.set_ylabel("DOS $g(E)$ (a.u.)", fontsize=9.8, color=NAVY)

    # 0D: delta spikes (quantum dot — "artificial atom"!)
    ax = axes[1, 1]
    ax.set_facecolor("white")
    for en in [0.8, 1.8, 2.7, 3.5]:
        ax.plot([en, en], [0, 3.0], color="#7C3AED", lw=3.0)
        ax.scatter([en], [3.0], color="#7C3AED", s=38, zorder=5)
    ax.set_ylim(0, 3.6)
    ax.set_title(r"0D Quantum Dot: $g_{0D}(E) = \sum_n \delta(E - E_n)$", fontsize=11, fontweight="bold", color="#6D28D9")
    ax.set_xlabel("Energy $E$ (arb. units)", fontsize=9.8, color=NAVY)

    for ax in axes.ravel():
        ax.set_xlim(0, 4.2)
        ax.grid(True, linestyle=":", color="#E2E8F0", lw=0.8)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        for s in ["left", "bottom"]:
            ax.spines[s].set_color("#94A3B8")
        ax.set_yticks([])

    fig.suptitle("Density of States Across Dimensionality (Bulk → Quantum Dot)", fontsize=12.8, fontweight="bold", color=NAVY, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = FIG_DIR / "fig5_2_dos_dimensionality.png"
    plt.savefig(out, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig5_3_bcs_and_hull() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5), dpi=220)
    fig.patch.set_facecolor("white")

    # Panel (a): Standard BCS interpolation Delta(T)/Delta(0) = tanh(1.74 * sqrt(Tc/T - 1))
    ax = axes[0]
    ax.set_facecolor("white")
    t_norm = np.linspace(0.01, 1.0, 400)
    gap_norm = np.tanh(1.74 * np.sqrt(1.0 / t_norm - 1.0))
    gap_norm = np.append(gap_norm, 0.0)
    t_plot = np.append(t_norm, 1.0)
    ax.plot(t_plot, gap_norm, color=NAVY, lw=2.6, label=r"BCS gap $\Delta(T)/\Delta(0)$")
    ax.fill_between(t_plot, 0, gap_norm, color="#CCFBF1", alpha=0.45, label="Superconducting phase")
    ax.axvline(1.0, color=AMBER, lw=1.6, ls="--")
    ax.text(1.02, 0.55, "Normal\nmetal\n($T > T_c$)", fontsize=8.8, color="#B45309", fontweight="bold")
    ax.text(0.32, 0.28, r"$2\Delta(0) \approx 3.52\,k_{\mathrm{B}}T_c$" + "\nAl: 1.2 K | Ta: 4.5 K | Nb: 9.3 K", fontsize=8.5, color=NAVY,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CBD5E1"))
    ax.set_xlim(0.0, 1.22)
    ax.set_ylim(-0.04, 1.12)
    ax.set_xlabel(r"Reduced temperature $T / T_c$", fontsize=10.5, color=NAVY)
    ax.set_ylabel(r"Normalized gap $\Delta(T) / \Delta(0)$", fontsize=10.5, color=NAVY)
    ax.set_title("(a) BCS Superconducting Energy Gap", fontsize=11.5, fontweight="bold", color=NAVY, pad=8)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.4)
    ax.grid(True, linestyle=":", color="#E2E8F0", lw=0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#94A3B8")

    # Panel (b): Illustrative toy binary convex hull (A_{1-x} B_x)
    ax = axes[1]
    ax.set_facecolor("white")
    x_hull = [0.0, 0.5, 1.0]
    e_hull = [0.0, -0.50, 0.0]
    ax.plot(x_hull, e_hull, color=TEAL, lw=2.6, zorder=3, label=r"Convex hull ($E_{\mathrm{hull}} = 0$, stable)")
    ax.scatter(x_hull, e_hull, color=TEAL, s=85, edgecolors="white", lw=1.2, zorder=5)
    ax.scatter([0.25, 0.78], [-0.18, -0.09], color=AMBER, marker="D", s=80, edgecolors="white", lw=1.0, zorder=5, label=r"Above hull ($E_{\mathrm{hull}} > 0$, metastable)")
    # Vertical arrow showing E_hull at x=0.25
    ax.annotate("", xy=(0.25, -0.18), xytext=(0.25, -0.25), arrowprops=dict(arrowstyle="<->", color="#DC2626", lw=1.8))
    ax.text(0.28, -0.20, r"$E_{\mathrm{hull}} = +0.07$" + "\neV/atom", fontsize=8.3, color="#DC2626", fontweight="bold", va="center")

    ax.text(0.02, 0.03, "A", fontsize=9.8, fontweight="bold", color=NAVY)
    ax.text(0.96, 0.03, "B", fontsize=9.8, fontweight="bold", color=NAVY)
    ax.text(0.50, -0.57, "AB", ha="center", fontsize=9.8, fontweight="bold", color=TEAL)

    ax.set_xlim(-0.06, 1.06)
    ax.set_ylim(-0.64, 0.16)
    ax.set_xlabel(r"Composition fraction $x$ in $\mathrm{A}_{1-x}\mathrm{B}_x$", fontsize=10.5, color=NAVY)
    ax.set_ylabel(r"Formation enthalpy $\Delta H_f$ (eV/atom)", fontsize=10.5, color=NAVY)
    ax.set_title("(b) Thermodynamic Convex Hull (Illustrative Toy)", fontsize=11.5, fontweight="bold", color=TEAL, pad=8)
    ax.legend(loc="upper center", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.9)
    ax.grid(True, linestyle=":", color="#E2E8F0", lw=0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#94A3B8")

    plt.tight_layout(pad=2.0)
    out = FIG_DIR / "fig5_3_bcs_gap_and_convex_hull.png"
    plt.savefig(out, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    reciprocal_lattice_check()
    dos_and_bcs_and_loss()
    plot_fig5_1_bands_and_valleys()
    plot_fig5_2_dos_dimensionality()
    plot_fig5_3_bcs_and_hull()
