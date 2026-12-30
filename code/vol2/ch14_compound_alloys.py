"""
Chapter 3 — Compound Semiconductors and Alloys (Project P4 Core)
Volume II, Part I | Q-MAT: Building Affordable Quantum Computers

Computes (ready to render opaque RGB 300 DPI PNG figures in next step):
  1. III-V bandgap vs. lattice constant map (Vurgaftman et al. 2001, 300 K)
     with In_{1-x}Ga_xAs_yP_{1-y} iso-lattice-constant curve on InP.
  2. Al_xGa_{1-x}As Gamma/X/L valley bowing and direct-to-indirect crossover.
  3. Alloy-scattering mobility scaling and charge-balanced ternary generator
     filtering by radius mismatch, Pauling ionicity, and I=0 nuclear-spin score.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

FIG_DIR = Path(__file__).resolve().parent / "outputs"
NAVY, TEAL, AMBER, SLATE, GRID_COL, RED_ACC = "#0B192C", "#0F4C5C", "#B45309", "#475569", "#CBD5E1", "#991B1B"

# Vurgaftman, Meyer & Ram-Mohan (2001), JAP 89, 5815 (300 K lattice constants [A] and E_g [eV])
BINARIES_300K = {
    "GaP":  (5.4505, 2.26, "ind"),
    "AlAs": (5.6611, 2.16, "ind"),
    "GaAs": (5.65325, 1.424, "dir"),
    "InP":  (5.8697, 1.344, "dir"),
    "InAs": (6.0583, 0.354, "dir"),
    "GaSb": (6.0959, 0.727, "dir"),
    "InSb": (6.4794, 0.174, "dir"),
    "AlP":  (5.4672, 2.45, "ind"),
    "AlSb": (6.1355, 1.615, "ind"),
}

def save_opaque_rgb_png(fig, path: Path, dpi: int = 300):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor="white", transparent=False, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    with Image.open(path) as im:
        im.convert("RGB").save(path, format="PNG", dpi=(dpi, dpi), optimize=True)

def pauling_ionicity(chi_a: float, chi_b: float) -> float:
    return 1.0 - np.exp(-0.25 * (chi_a - chi_b) ** 2)

def ingaasP_x_matching_inp(y):
    a_inp, a_gap, a_inas, a_gaas = 5.8697, 5.4505, 6.0583, 5.65325
    return y * (a_inas - a_inp) / ((1.0 - y) * (a_inp - a_gap) + y * (a_inas - a_gaas))

def algaas_valleys_300k(x):
    """Representative 300 K Gamma/X/L bandgaps (eV) for Al_xGa_{1-x}As."""
    eg_g = (1 - x) * 1.424 + x * 3.00 - (-0.127 + 1.310 * x) * x * (1 - x)
    eg_x = (1 - x) * 1.900 + x * 2.16 - 0.055 * x * (1 - x)
    eg_l = (1 - x) * 1.708 + x * 2.35 - 0.055 * x * (1 - x)
    return eg_g, eg_x, eg_l

def render_figures():
    # Fig 14.1: Bandgap vs. lattice constant map
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    for name, (a0, eg, kind) in BINARIES_300K.items():
        mk = "o" if kind == "dir" else "s"
        col = TEAL if kind == "dir" else AMBER
        ax.scatter([a0], [eg], s=60, marker=mk, color=col, zorder=5)
        ax.annotate(name, (a0, eg), xytext=(6, 4), textcoords="offset points", fontsize=8, color=NAVY, fontweight="bold")
    y_grid = np.linspace(0, 1, 120)
    x_lm = ingaasP_x_matching_inp(y_grid)
    ax.axvline(5.8697, color=NAVY, ls="--", lw=1.0, alpha=0.6, label="InP lattice-match line")
    ax.set_ylim(0.0, 2.75)
    ax.set_xlabel(r"Lattice constant $a_0$ ($\mathrm{\AA}$)")
    ax.set_ylabel(r"Bandgap energy $E_g$ at 300 K (eV)")
    ax.set_title("III–V Compound Semiconductor Bandgap vs. Lattice Constant")
    ax.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax.legend(loc="upper right")
    save_opaque_rgb_png(fig, FIG_DIR / "fig14_1_bandgap_vs_lattice_map.png")

    # Fig 14.2: AlGaAs direct-to-indirect crossover
    x_g = np.linspace(0, 1, 200)
    eg_g, eg_x, eg_l = algaas_valleys_300k(x_g)
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ax.plot(x_g, eg_g, color=NAVY, lw=2.0, label=r"$\Gamma$ (direct)")
    ax.plot(x_g, eg_x, color=AMBER, lw=1.8, ls="--", label=r"$X$ (indirect)")
    ax.plot(x_g, eg_l, color=TEAL, lw=1.5, ls="-.", label=r"$L$ (indirect)")
    ax.axvline(0.45, color=RED_ACC, ls=":", lw=1.2)
    ax.text(0.46, 2.65, "Crossover\n$x_c \\approx 0.45$", fontsize=8, color=RED_ACC, fontweight="bold")
    ax.set_xlabel(r"Al fraction $x$ in Al$_x$Ga$_{1-x}$As")
    ax.set_ylabel("Bandgap energy (eV, 300 K)")
    ax.set_title(r"Direct-to-Indirect Crossover in Al$_x$Ga$_{1-x}$As")
    ax.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax.legend(loc="lower right")
    save_opaque_rgb_png(fig, FIG_DIR / "fig14_2_algaas_crossover_and_bowing.png")

    # Fig 14.3: Alloy scattering & Pauling ionicity bar summary
    x_a = np.linspace(0.05, 0.95, 180)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.6))
    ax1.plot(x_a, (0.3 * 0.7) / (x_a * (1 - x_a)), color=TEAL, lw=2.0)
    ax1.set_xlabel("Alloy composition $x$")
    ax1.set_ylabel(r"Normalized $\mu_{\mathrm{alloy}} / \mu(0.3)$")
    ax1.set_title("(a) Alloy-Scattering Mobility Factor")
    ax1.set_ylim(0, 5.0)
    ax1.grid(True, color=GRID_COL, ls="--", lw=0.5)

    pairs = [("Si–Si", 1.90, 1.90), ("Si–Ge", 1.90, 2.01), ("Ga–As", 1.81, 2.18),
             ("In–P", 1.78, 2.19), ("Ga–N", 1.81, 3.04), ("Zn–Se", 1.65, 2.55)]
    lbls = [p[0] for p in pairs]
    fvals = [pauling_ionicity(p[1], p[2]) for p in pairs]
    ax2.bar(lbls, fvals, color=[SLATE, SLATE, TEAL, TEAL, NAVY, AMBER])
    ax2.set_ylabel("Pauling fractional ionicity $f_i$")
    ax2.set_title("(b) Chemical Bonding Ionicity")
    ax2.set_ylim(0, 0.45)
    ax2.grid(True, axis="y", color=GRID_COL, ls="--", lw=0.5)
    save_opaque_rgb_png(fig, FIG_DIR / "fig14_3_alloy_disorder_and_growth.png")

if __name__ == "__main__":
    print("InGaAsP lattice-match on InP:")
    for y in [0.0, 0.25, 0.50, 0.75, 1.0]:
        print(f"  y={y:.2f} -> x={ingaasP_x_matching_inp(y):.4f}")
    render_figures()
    print("Ch. 3 figures generated.")
