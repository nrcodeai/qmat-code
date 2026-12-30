"""
Chapter 5 — Two-Dimensional Semiconductor Materials (Project P6 Core)
Volume II, Part I | Q-MAT: Building Affordable Quantum Computers

Computes (ready to render opaque RGB 300 DPI PNG figures in next step):
  1. Exact nearest-neighbor tight-binding dispersion of monolayer graphene
     showing Dirac cones at K / K'.
  2. Moire superlattice periodicity L_M(theta, delta) for twisted homobilayer
     MoS2 and heterobilayer MoS2/WS2 / graphene/h-BN.
  3. RC readout cutoff frequency impact of 2D contact resistance R_c.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

FIG_DIR = Path(__file__).resolve().parent / "outputs"
NAVY, TEAL, AMBER, SLATE, GRID_COL = "#0B192C", "#0F4C5C", "#B45309", "#475569", "#CBD5E1"

def save_opaque_rgb_png(fig, path: Path, dpi: int = 300):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor="white", transparent=False, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    with Image.open(path) as im:
        im.convert("RGB").save(path, format="PNG", dpi=(dpi, dpi), optimize=True)

def graphene_tb_energy(kx, ky, t: float = 2.7, a_cc: float = 1.42):
    """Exact nearest-neighbor graphene dispersion E(k) in eV (a_cc in Angstroms)."""
    a = np.sqrt(3.0) * a_cc
    f_k = 1.0 + 4.0 * np.cos(0.5 * kx * a) * np.cos(0.5 * np.sqrt(3.0) * ky * a) + 4.0 * np.cos(0.5 * kx * a) ** 2
    return t * np.sqrt(np.maximum(f_k, 0.0))

def moire_wavelength_nm(a0_A: float, theta_deg: float, delta: float = 0.0):
    theta_rad = np.radians(theta_deg)
    return (a0_A * 0.1) / np.sqrt(delta ** 2 + theta_rad ** 2)

def render_figures():
    a_cc = 1.42
    a = np.sqrt(3.0) * a_cc
    k_vec = np.linspace(-2.2 * np.pi / a, 2.2 * np.pi / a, 160)
    KX, KY = np.meshgrid(k_vec, k_vec)
    E = graphene_tb_energy(KX, KY)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8))
    fig.subplots_adjust(wspace=0.45)
    cf = ax1.contourf(KX, KY, E, levels=24, cmap="viridis")
    fig.colorbar(cf, ax=ax1, label=r"$|E(\mathbf{k})|$ (eV)")
    ax1.set_xlabel(r"$k_x$ ($\mathrm{\AA}^{-1}$)")
    ax1.set_ylabel(r"$k_y$ ($\mathrm{\AA}^{-1}$)")
    ax1.set_title("(a) Graphene Tight-Binding Conduction Band")

    kx_line = np.linspace(-1.8 * np.pi / a, 1.8 * np.pi / a, 300)
    e_line = graphene_tb_energy(kx_line, np.full_like(kx_line, 2.0 * np.pi / (np.sqrt(3.0) * a)))
    ax2.plot(kx_line, e_line, color=NAVY, lw=2.0, label="Conduction (+)")
    ax2.plot(kx_line, -e_line, color=AMBER, lw=2.0, label="Valence (−)")
    ax2.axhline(0.0, color=SLATE, ls=":", lw=0.9)
    ax2.set_xlabel(r"$k_x$ slice through $K/K'$ ($\mathrm{\AA}^{-1}$)")
    ax2.set_ylabel("Energy $E$ (eV)")
    ax2.set_title("(b) Linear Dirac Cones ($E_g = 0$)")
    ax2.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax2.legend()
    save_opaque_rgb_png(fig, FIG_DIR / "fig16_1_graphene_dirac_and_tmd.png")

    th = np.linspace(0.3, 10.0, 200)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8))
    fig.subplots_adjust(wspace=0.45)
    ax1.plot(th, moire_wavelength_nm(3.16, th, 0.0), color=NAVY, lw=2.0, label=r"Twisted MoS$_2$ ($\delta=0$)")
    ax1.plot(th, moire_wavelength_nm(2.46, th, 0.017), color=TEAL, lw=2.0, ls="--", label=r"Graphene / h-BN ($\delta=1.7\%$)")
    ax1.set_xlabel(r"Twist angle $\theta$ (degrees)")
    ax1.set_ylabel(r"Moiré wavelength $L_M$ (nm)")
    ax1.set_title("(a) Moiré Superlattice Periodicity")
    ax1.set_ylim(0, 45)
    ax1.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax1.legend()

    rc_ohm = np.logspace(2, 5.5, 200)
    C_dot = 50e-15  # 50 fF
    f_rc_MHz = 1.0 / (2.0 * np.pi * rc_ohm * C_dot) * 1e-6
    ax2.loglog(rc_ohm / 1e3, f_rc_MHz, color=AMBER, lw=2.1)
    ax2.axhline(100.0, color=NAVY, ls="--", lw=1.0, label="100 MHz target")
    ax2.set_xlabel(r"Contact resistance $R_c$ (k$\Omega$)")
    ax2.set_ylabel(r"RC readout bandwidth $f_{\mathrm{RC}}$ (MHz)")
    ax2.set_title("(b) Contact-Resistance Bandwidth Limit ($C=50$ fF)")
    ax2.grid(True, which="both", color=GRID_COL, ls="--", lw=0.5)
    ax2.legend()
    save_opaque_rgb_png(fig, FIG_DIR / "fig16_2_moire_and_vdw_stack.png")

if __name__ == "__main__":
    for deg in [0.5, 1.0, 2.0, 5.0]:
        print(f"Twisted MoS2 theta={deg} deg -> L_M = {moire_wavelength_nm(3.16, deg):.2f} nm")
    render_figures()
    print("Ch. 5 figures generated.")
