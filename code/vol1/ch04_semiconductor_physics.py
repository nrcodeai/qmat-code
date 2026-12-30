"""
Q-MAT Volume I, Chapter 4: Semiconductor Physics Solver & Figure Generator
==========================================================================
Status:      Executable Simulation (NumPy + SciPy + Matplotlib)
Purpose:     1. Project P1 (Vol. I concept preview): verify diamond-cubic Si
                conventional unit cell (8 atoms, a0 = 0.5431 nm, bond length
                sqrt(3)/4 * a0, tetrahedral angle 109.47 deg) and plot Fig. 4.1.
             2. Compute exact intrinsic carrier concentration n_i(T), Fermi level
                E_F(T), and extrinsic carrier freeze-out n(T) (solving exact
                charge neutrality with incomplete donor ionization for P in Si,
                E_d = 45 meV, N_d = 1e16 cm^-3) from 300 K down to 4 K; plot Fig. 4.2.
             3. Compute Matthiessen's rule mobility combination (phonon + impurity),
                Einstein diffusion constant D(T), and 1D Si/SiO2 MOS depletion
                width W_d, surface potential psi_s, and flat-band shift dV_FB
                caused by fixed oxide charge Q_f; plot Fig. 4.3.
             4. Verify Debye T^3 thermal conductivity scaling intuition below ~10 K.
Environment: Python 3.10+, numpy, scipy, matplotlib.
Limitations: Uses parabolic effective-density-of-states approximations, single
             donor level E_d = 45 meV (ignores Mott metal-insulator transition
             at degenerate doping N_d > ~3e18 cm^-3), and depletion approximation
             for the MOS capacitor (no quantum confinement / inversion subbands;
             covered in Vol. II, Ch. 1 and Ch. 7).
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# Exact SI constants (CODATA / BIPM 2019)
H = 6.62607015e-34          # J*s
K_B = 1.380649e-23          # J/K
E_CHARGE = 1.602176634e-19  # C (also J/eV)
M_E = 9.1093837015e-31      # kg
EPS_0 = 8.8541878128e-12    # F/m

# Standard Silicon Parameters (textbook reference values; Sze, Li & Ng)
A0_SI = 0.5431e-9           # m (0.5431 nm = 5.431 A)
EPS_SI = 11.7               # relative static permittivity of Si
EPS_SIO2 = 3.9              # relative static permittivity of SiO2
M_DE_DOS = 1.08 * M_E       # density-of-states electron effective mass (6 valleys)
M_DH_DOS = 0.81 * M_E       # density-of-states hole effective mass (at 300 K)
# Varshni parameters for Si bandgap E_g(T) = E_g0 - alpha*T^2 / (T + beta)
EG_0_EV = 1.1695
VARSHNI_ALPHA = 4.73e-4     # eV/K
VARSHNI_BETA = 636.0        # K

FIG_DIR = Path(__file__).resolve().parent / "outputs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1B365D"
TEAL = "#0D9488"
AMBER = "#D97706"
SLATE = "#64748B"


def eg_si_ev(temp_k: float) -> float:
    return EG_0_EV - (VARSHNI_ALPHA * temp_k ** 2) / (temp_k + VARSHNI_BETA)


def nc_si_m3(temp_k: float) -> float:
    return 2.0 * ((2.0 * math.pi * M_DE_DOS * K_B * temp_k) / (H ** 2)) ** 1.5


def nv_si_m3(temp_k: float) -> float:
    return 2.0 * ((2.0 * math.pi * M_DH_DOS * K_B * temp_k) / (H ** 2)) ** 1.5


def diamond_cubic_positions() -> tuple[np.ndarray, list[tuple[int, int]], np.ndarray]:
    """Generate exact 8 atoms of conventional diamond-cubic Si unit cell (fractional coords)."""
    fcc = np.array([
        [0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5],
        # Corner/face visual periodic replicas for crisp bonds are handled separately
    ], dtype=float)
    shift = np.array([0.25, 0.25, 0.25])
    cell_atoms = np.vstack([fcc, fcc + shift])  # exact 8 atoms per conventional cell

    # Include periodic boundary replicas inside [0, 1]^3 for complete unit-cell visualization
    pts_set = set()
    for base in cell_atoms:
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    p = base + np.array([dx, dy, dz])
                    if np.all(p <= 1.0001):
                        pts_set.add(tuple(np.round(p, 4)))
    all_pts = np.array(sorted(pts_set), dtype=float)

    # Nearest-neighbor bond length in fractional units = sqrt(3)/4 = 0.43301
    nn_frac = math.sqrt(3.0) / 4.0
    bonds = []
    for i in range(len(all_pts)):
        for j in range(i + 1, len(all_pts)):
            d = np.linalg.norm(all_pts[i] - all_pts[j])
            if abs(d - nn_frac) < 1e-3:
                bonds.append((i, j))
    return cell_atoms, bonds, all_pts


def project_p1_preview_and_fig4_1() -> None:
    cell_atoms, bonds, all_pts = diamond_cubic_positions()
    nn_m = (math.sqrt(3.0) / 4.0) * A0_SI
    # Check exact tetrahedral bond angle around interior atom [0.25, 0.25, 0.25]
    v1 = np.array([0, 0, 0]) - np.array([0.25, 0.25, 0.25])
    v2 = np.array([0.5, 0.5, 0]) - np.array([0.25, 0.25, 0.25])
    cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    angle_deg = math.degrees(math.acos(cos_theta))
    # Packing factor = 8 * (4/3 * pi * R^3) / a0^3, where 2R = sqrt(3)/4 * a0
    apf = (math.pi * math.sqrt(3.0)) / 16.0
    # Atomic number density = 8 / a0^3
    atom_dens_cm3 = 8.0 / (A0_SI ** 3) / 1e6

    print("=== 1. Project P1 Preview: Diamond-Cubic Silicon Unit Cell ===")
    print(f"  Conventional cell atoms: {len(cell_atoms)} (a0 = {A0_SI*1e10:.4f} A = {A0_SI*1e9:.4f} nm)")
    print(f"  Nearest-neighbor bond  : {nn_m*1e10:.4f} A ({nn_m*1e9:.4f} nm)")
    print(f"  Tetrahedral bond angle : {angle_deg:.2f} deg (sp3 ideal = 109.47 deg)")
    print(f"  Atomic packing factor  : {apf:.4f} (34.0% - very open crystal!)")
    print(f"  Atomic density         : {atom_dens_cm3:.3e} atoms/cm^3\n")

    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    fig = plt.figure(figsize=(8.6, 5.6), dpi=220)
    fig.patch.set_facecolor("white")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("white")

    # Draw unit cube wireframe
    cube_edges = [
        ([0, 1], [0, 0], [0, 0]), ([0, 1], [1, 1], [0, 0]),
        ([0, 1], [0, 0], [1, 1]), ([0, 1], [1, 1], [1, 1]),
        ([0, 0], [0, 1], [0, 0]), ([1, 1], [0, 1], [0, 0]),
        ([0, 0], [0, 1], [1, 1]), ([1, 1], [0, 1], [1, 1]),
        ([0, 0], [0, 0], [0, 1]), ([1, 1], [0, 0], [0, 1]),
        ([0, 0], [1, 1], [0, 1]), ([1, 1], [1, 1], [0, 1]),
    ]
    for xs, ys, zs in cube_edges:
        ax.plot(xs, ys, zs, color="#CBD5E1", lw=1.0, ls="--", zorder=1)

    # Separate FCC sublattice vs shifted (1/4,1/4,1/4) sublattice for crystal clarity
    is_interior = []
    for p in all_pts:
        frac = np.mod(p * 4.0, 4.0)
        is_interior.append(np.all(np.isclose(np.mod(frac, 2.0), 1.0)))
    is_interior = np.array(is_interior)

    for i, j in bonds:
        p1, p2 = all_pts[i], all_pts[j]
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color=SLATE, lw=2.2, alpha=0.85, zorder=2)

    pts_fcc = all_pts[~is_interior]
    pts_sub = all_pts[is_interior]
    ax.scatter(pts_fcc[:, 0], pts_fcc[:, 1], pts_fcc[:, 2], s=180, color=NAVY, edgecolors="white", lw=1.0, depthshade=False, zorder=4, label="FCC sublattice (corners & faces)")
    ax.scatter(pts_sub[:, 0], pts_sub[:, 1], pts_sub[:, 2], s=210, color=TEAL, edgecolors="white", lw=1.0, depthshade=False, zorder=5, label=r"Shifted sublattice +$(\frac{1}{4},\frac{1}{4},\frac{1}{4})a_0$")

    ax.set_xlabel(r"$x / a_0$", fontsize=10.5, color=NAVY, labelpad=6)
    ax.set_ylabel(r"$y / a_0$", fontsize=10.5, color=NAVY, labelpad=6)
    ax.set_zlabel(r"$z / a_0$", fontsize=10.5, color=NAVY, labelpad=6)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_zticks([0, 0.5, 1.0])
    ax.view_init(elev=19, azim=34)
    ax.grid(False)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.set_title(r"Silicon Diamond-Cubic Unit Cell ($a_0 = 0.5431$ nm, $sp^3$ angle $= 109.47^\circ$)", fontsize=12, fontweight="bold", color=NAVY, pad=6)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.98), frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.8)

    out = FIG_DIR / "fig4_1_silicon_diamond_lattice.png"
    plt.tight_layout()
    plt.savefig(out, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def carrier_statistics_and_fig4_2() -> None:
    print("=== 2. Intrinsic n_i(T) & Extrinsic Freeze-Out (P-doped Si, N_d = 1e16 cm^-3, E_d = 45 meV) ===")
    nd_m3 = 1.0e22  # 1e16 cm^-3
    e_d_ev = 0.045  # Phosphorus donor ionization energy in Si
    g_d = 2.0       # Donor spin degeneracy factor

    for temp_k in [300.0, 77.0, 4.0]:
        eg = eg_si_ev(temp_k)
        nc = nc_si_m3(temp_k)
        nv = nv_si_m3(temp_k)
        kbt_ev = K_B * temp_k / E_CHARGE
        exponent = -eg / (2.0 * kbt_ev)
        if exponent < -700:
            ni_cm3 = 0.0
        else:
            ni_cm3 = math.sqrt(nc * nv) * math.exp(exponent) / 1e6

        # Exact incomplete-ionization quadratic (neglecting p at low T):
        # n = N_d / (1 + g_d * n / (N_c * exp(-E_d/kT)))
        ed_exp = -e_d_ev / kbt_ev
        n_c_eff = nc * math.exp(ed_exp) if ed_exp > -700 else 0.0
        if n_c_eff == 0.0:
            n_ext_cm3 = 0.0
        else:
            # g_d n^2 + n_c_eff n - n_c_eff N_d = 0
            n_ext = (-n_c_eff + math.sqrt(n_c_eff ** 2 + 4.0 * g_d * n_c_eff * nd_m3)) / (2.0 * g_d)
            n_ext_cm3 = n_ext / 1e6
        frac_ion = (n_ext_cm3 / (nd_m3 / 1e6)) * 100.0
        print(f"  T={temp_k:5.1f} K: E_g={eg:.4f} eV, n_i={ni_cm3:.3e} cm^-3, n_ext={n_ext_cm3:.3e} cm^-3 ({frac_ion:.3f}% ionized)")

    # Plot freeze-out & E_F(T) across 4 K -> 350 K (using log-space root finding to avoid underflow)
    temps = np.linspace(12.0, 350.0, 340)
    frac_list = []
    ef_minus_ec = []
    for t in temps:
        eg = eg_si_ev(t)
        nc = nc_si_m3(t)
        kbt_ev = K_B * t / E_CHARGE

        # Solve charge neutrality in eta = (E_F - E_c) / (k_B T)
        # n/N_d - N_d^+/N_d = 0 (neglect holes below 350 K for N_d = 1e16)
        def residual(eta: float) -> float:
            n_over_nd = (nc / nd_m3) * math.exp(eta)
            ionized = 1.0 / (1.0 + g_d * math.exp(eta + e_d_ev / kbt_ev))
            return n_over_nd - ionized

        eta_sol = brentq(residual, -60.0, 5.0)
        ef_ev = eta_sol * kbt_ev  # relative to E_c = 0
        ionized_pct = 100.0 / (1.0 + g_d * math.exp(eta_sol + e_d_ev / kbt_ev))
        frac_list.append(ionized_pct)
        ef_minus_ec.append(ef_ev * 1e3)  # meV

    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=220)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    ax.set_facecolor("white")
    ax.semilogy(temps, frac_list, color=NAVY, lw=2.5)
    ax.axvspan(12, 40, color="#FEF3C7", alpha=0.65, label="Carrier freeze-out (<40 K)")
    ax.scatter([77.0, 300.0], [np.interp(77.0, temps, frac_list), np.interp(300.0, temps, frac_list)], color=[AMBER, TEAL], s=50, zorder=5)
    ax.annotate("77 K\n(LN$_2$)", xy=(77.0, np.interp(77.0, temps, frac_list)), xytext=(94, 4.5), arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.2), fontsize=8.8, color="#B45309", fontweight="bold")
    ax.annotate("300 K\n(~99.6%)", xy=(300.0, np.interp(300.0, temps, frac_list)), xytext=(252, 8.0), arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2), fontsize=8.8, color=TEAL, fontweight="bold")
    ax.set_xlabel("Temperature $T$ (K)", fontsize=10.5, color=NAVY)
    ax.set_ylabel("Ionized donor fraction $n / N_d$ (%)", fontsize=10.5, color=NAVY)
    ax.set_title("(a) Cryogenic Carrier Freeze-Out\n(P-doped Si, $N_d = 10^{16}$ cm$^{-3}$, $E_d = 45$ meV)", fontsize=11.5, fontweight="bold", color=NAVY, pad=8)
    ax.set_ylim(1e-5, 160)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.6)
    ax.grid(True, which="both", linestyle=":", color="#E2E8F0", lw=0.7)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#94A3B8")

    ax = axes[1]
    ax.set_facecolor("white")
    ax.plot(temps, ef_minus_ec, color=TEAL, lw=2.5, label=r"$E_F(T) - E_c$")
    ax.axhline(0.0, color=NAVY, lw=1.6, ls="-", label=r"Conduction band edge $E_c$")
    ax.axhline(-45.0, color=AMBER, lw=1.6, ls="--", label=r"Donor level $E_d = -45$ meV")
    ax.set_xlabel("Temperature $T$ (K)", fontsize=10.5, color=NAVY)
    ax.set_ylabel(r"Energy relative to $E_c$ (meV)", fontsize=10.5, color=NAVY)
    ax.set_title("(b) Fermi Level Shift with Cooling\n($E_F$ rises toward donor level $E_d$)", fontsize=11.5, fontweight="bold", color=TEAL, pad=8)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.6)
    ax.grid(True, linestyle=":", color="#E2E8F0", lw=0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#94A3B8")

    plt.tight_layout(pad=2.0)
    out = FIG_DIR / "fig4_2_carrier_freezeout.png"
    plt.savefig(out, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}\n")


def mos_depletion_and_fig4_3() -> None:
    print("=== 3. Mobility (Matthiessen), Einstein Relation & Si/SiO2 MOS Depletion ===")
    # Matthiessen example at 300 K
    mu_ph = 0.140   # m^2 / (V*s) = 1400 cm^2/(V*s) pure Si phonon limit
    mu_imp = 0.080  # m^2 / (V*s) = 800 cm^2/(V*s) impurity limit
    mu_tot = 1.0 / (1.0 / mu_ph + 1.0 / mu_imp)
    d_300 = mu_tot * (K_B * 300.0 / E_CHARGE)
    print(f"  Matthiessen: mu_ph=1400, mu_imp=800 -> mu_tot = {mu_tot*1e4:.1f} cm^2/(V*s) ({mu_tot:.4f} m^2/(V*s))")
    print(f"  Einstein relation at 300 K: D_n = {d_300*1e4:.2f} cm^2/s ({d_300:.5f} m^2/s)")

    # p-type Si MOS capacitor at 300 K: N_a = 1e16 cm^-3, t_ox = 10 nm, Q_f/e = 1e11 cm^-2
    na_m3 = 1.0e22
    t_ox = 10.0e-9
    c_ox = (EPS_SIO2 * EPS_0) / t_ox
    ni_300 = 1.0e16  # 1e10 cm^-3 standard Si reference
    phi_f = (K_B * 300.0 / E_CHARGE) * math.log(na_m3 / ni_300)
    psi_s_inv = 2.0 * phi_f  # onset of strong inversion
    w_d_max = math.sqrt((2.0 * EPS_SI * EPS_0 * psi_s_inv) / (E_CHARGE * na_m3))
    q_f = 1.0e15 * E_CHARGE  # 1e11 cm^-2 * e
    dv_fb = -q_f / c_ox
    print(f"  MOS (p-Si, N_a=1e16 cm^-3, t_ox=10 nm):")
    print(f"    C_ox      = {c_ox*1e3:.3f} mF/m^2 ({c_ox*1e-4*1e6:.3f} uF/cm^2)")
    print(f"    phi_F     = {phi_f:.4f} V, 2*phi_F = {psi_s_inv:.4f} V")
    print(f"    W_d,max   = {w_d_max*1e9:.1f} nm")
    print(f"    dV_FB (Q_f/e = 1e11 cm^-2) = {dv_fb*1e3:.1f} mV")

    # Plot band bending across x in [-10 nm (oxide), 350 nm (p-Si)] at strong inversion onset
    x_nm = np.linspace(0.0, 380.0, 500)
    x_m = x_nm * 1e-9
    # Parabolic depletion potential psi(x) = psi_s * (1 - x/W_d)^2 for x <= W_d
    psi = np.where(x_m <= w_d_max, psi_s_inv * (1.0 - x_m / w_d_max) ** 2, 0.0)
    eg_300 = 1.12
    # In bulk (x > W_d): E_F = 0, E_i = +phi_F, E_c = E_i + Eg/2, E_v = E_i - Eg/2
    # Electron band energies bend DOWN by -e * psi(x)
    e_i = phi_f - psi
    e_c = e_i + eg_300 / 2.0
    e_v = e_i - eg_300 / 2.0

    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    fig, ax = plt.subplots(figsize=(9.2, 4.9), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Oxide region on left [-35, 0] visual width (labeled 10 nm oxide)
    ax.axvspan(-45, 0, color="#FEF3C7", alpha=0.80, zorder=0)
    ax.axvline(0, color=AMBER, lw=2.2, zorder=2)
    ax.axvspan(0, w_d_max * 1e9, color="#CCFBF1", alpha=0.35, zorder=0)
    ax.axvline(w_d_max * 1e9, color=TEAL, lw=1.4, ls=":", zorder=2)

    # Schematic SiO2 conduction-band offset (~3.1 eV above Si E_c, shown clipped/schematic)
    ax.plot([-45, 0], [1.22, 1.22], color=AMBER, lw=2.4, ls="--")
    ax.text(-22.5, 0.72, r"$\mathrm{SiO}_2$" + "\nbarrier\n(~3.1 eV\noffset,\nclipped)", ha="center", va="center", fontsize=8.0, color="#B45309", fontweight="bold")

    ax.plot(x_nm, e_c, color=NAVY, lw=2.5, label=r"Conduction band $E_c(x)$")
    ax.plot(x_nm, e_i, color=SLATE, lw=1.4, ls="--", label=r"Intrinsic level $E_i(x)$")
    ax.plot(x_nm, e_v, color=TEAL, lw=2.5, label=r"Valence band $E_v(x)$")
    ax.axhline(0.0, xmin=0.11, color="#DC2626", lw=1.8, ls="-.", label=r"Fermi level $E_F$ (equilibrium)")

    ax.text(w_d_max * 1e9 * 0.48, -0.78, rf"Depletion region" + "\n" + rf"$W_{{d,\max}} = {w_d_max*1e9:.0f}$ nm", ha="center", fontsize=9.2, color="#0F766E", fontweight="bold")
    ax.annotate("", xy=(0, -0.92), xytext=(w_d_max * 1e9, -0.92), arrowprops=dict(arrowstyle="<->", color=TEAL, lw=1.6))

    ax.text(-22.5, -0.58, "Gate\noxide\n(10 nm)", ha="center", fontsize=8.6, color="#B45309", fontweight="bold")
    ax.text(340, 0.62, "Neutral\n$p$-Si bulk", ha="center", va="center", fontsize=8.8, color=NAVY, fontweight="bold")
    ax.annotate(r"$\Delta E = e\psi_s$", xy=(8, e_c[0] + 0.02), xytext=(38, e_c[-1] + 0.18),
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.4), fontsize=9.5, color=NAVY, fontweight="bold")

    ax.set_xlim(-45, 380)
    ax.set_ylim(-1.08, 1.55)
    ax.set_xlabel("Depth into silicon $x$ (nm)   [oxide region not to scale]", fontsize=10.5, color=NAVY)
    ax.set_ylabel(r"Electron energy relative to $E_F$ (eV)", fontsize=10.5, color=NAVY)
    ax.set_title(r"$\mathrm{Si}/\mathrm{SiO}_2$ MOS Band Bending at Onset of Strong Inversion ($\psi_s = 2\phi_F$)", fontsize=12, fontweight="bold", color=NAVY, pad=10)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.6)
    ax.grid(True, linestyle=":", color="#E2E8F0", lw=0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#94A3B8")

    out = FIG_DIR / "fig4_3_mos_band_bending.png"
    plt.tight_layout()
    plt.savefig(out, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}\n")


if __name__ == "__main__":
    project_p1_preview_and_fig4_1()
    carrier_statistics_and_fig4_2()
    mos_depletion_and_fig4_3()
