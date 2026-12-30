"""
Chapter 6 — Superconducting and Photonic Materials
Volume II, Part I | Q-MAT: Building Affordable Quantum Computers

Computes (ready to render opaque RGB 300 DPI PNG figures in next step):
  1. Sheet kinetic inductance L_k,sq = hbar * R_sq / (pi * Delta) for Al,
     alpha-Ta, Nb, and NbTiN thin films.
  2. Participation-ratio TLS dielectric loss budget (1/Q_i = sum p_k tan d_k).
  3. Payne-Lacey quadratic sidewall-scattering loss scaling (sigma_rms^2)
     and Pockels electro-optic index shift for thin-film LiNbO3 (TFLN).
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

FIG_DIR = Path(__file__).resolve().parent / "outputs"
NAVY, TEAL, AMBER, SLATE, GRID_COL, RED_ACC = "#0B192C", "#0F4C5C", "#B45309", "#475569", "#CBD5E1", "#991B1B"

HBAR = 1.054571817e-34   # J*s
KB = 1.380649e-23        # J/K

def save_opaque_rgb_png(fig, path: Path, dpi: int = 300):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor="white", transparent=False, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    with Image.open(path) as im:
        im.convert("RGB").save(path, format="PNG", dpi=(dpi, dpi), optimize=True)

def sheet_kinetic_inductance_pH(R_sq: float, Tc_K: float) -> float:
    delta = 1.764 * KB * Tc_K
    return (HBAR * R_sq / (np.pi * delta)) * 1e12  # pH/sq

def render_figures():
    r_grid = np.logspace(-1, 3, 200)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.7))
    for name, tc, col in [("Al (1.2 K)", 1.2, AMBER), ("α-Ta (4.4 K)", 4.4, TEAL),
                          ("Nb (9.2 K)", 9.2, SLATE), ("NbTiN (12 K)", 12.0, NAVY)]:
        ax1.loglog(r_grid, [sheet_kinetic_inductance_pH(r, tc) for r in r_grid], color=col, lw=1.9, label=name)
    ax1.set_xlabel(r"Normal-state sheet resistance $R_{\mathrm{sq}}$ ($\Omega$/sq)")
    ax1.set_ylabel(r"Sheet kinetic inductance $L_{k,\mathrm{sq}}$ (pH/sq)")
    ax1.set_title("(a) Dirty-Limit Kinetic Inductance")
    ax1.grid(True, which="both", color=GRID_COL, ls="--", lw=0.5)
    ax1.legend(fontsize=7.5)

    # Participation-ratio Qi sweep vs oxide loss tangent (illustrative parametric)
    tand = np.logspace(-4, -2, 120)
    for p_tot, col, lbl in [(1e-3, NAVY, "p_tot = 10⁻³ (wide CPW)"),
                            (3e-3, TEAL, "p_tot = 3×10⁻³"),
                            (1e-2, AMBER, "p_tot = 10⁻² (tight gap)")]:
        qi = 1.0 / (p_tot * tand)
        ax2.loglog(tand, qi, color=col, lw=2.0, label=lbl)
    ax2.set_xlabel(r"Effective oxide loss tangent $\tan\delta$")
    ax2.set_ylabel(r"Internal quality factor $Q_i$ (TLS-limited)")
    ax2.set_title("(b) Interface Participation-Ratio Loss [COMP]")
    ax2.grid(True, which="both", color=GRID_COL, ls="--", lw=0.5)
    ax2.legend(fontsize=7.2)
    save_opaque_rgb_png(fig, FIG_DIR / "fig17_1_sc_kinetic_inductance_and_loss.png")

    # Fig 17.2: Payne-Lacey relative loss & Pockels index shift
    sig = np.linspace(0.5, 6.0, 200)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.7))
    ax1.plot(sig, (sig / 1.0) ** 2, color=NAVY, lw=2.1)
    ax1.scatter([1.0, 5.0], [1.0, 25.0], color=[TEAL, RED_ACC], s=46, zorder=5)
    ax1.set_xlabel(r"Sidewall RMS roughness $\sigma_{\mathrm{rms}}$ (nm)")
    ax1.set_ylabel(r"Relative scattering loss $\alpha_s / \alpha_s(1\,\mathrm{nm})$")
    ax1.set_title(r"(a) Payne–Lacey Scaling ($\propto \sigma_{\mathrm{rms}}^2$)")
    ax1.grid(True, color=GRID_COL, ls="--", lw=0.5)

    E_MV_m = np.linspace(0, 10, 200)
    n_e, r33 = 2.138, 30.9e-12  # representative LiNbO3 extraordinary index & r33 (m/V)
    dn = 0.5 * (n_e ** 3) * r33 * (E_MV_m * 1e6)
    ax2.plot(E_MV_m, dn * 1e4, color=TEAL, lw=2.1)
    ax2.set_xlabel(r"Applied electric field $E$ (MV/m)")
    ax2.set_ylabel(r"$|\Delta n|$ ($\times 10^{-4}$)")
    ax2.set_title(r"(b) Linear Pockels Shift in LiNbO$_3$")
    ax2.grid(True, color=GRID_COL, ls="--", lw=0.5)
    save_opaque_rgb_png(fig, FIG_DIR / "fig17_2_photonic_scattering_and_pockels.png")

if __name__ == "__main__":
    print(f"10 nm NbTiN (250 ohm/sq, 12 K): {sheet_kinetic_inductance_pH(250, 12.0):.2f} pH/sq")
    print(f"100 nm Al (0.3 ohm/sq, 1.2 K):  {sheet_kinetic_inductance_pH(0.3, 1.2):.2f} pH/sq")
    render_figures()
    print("Ch. 6 figures generated.")
