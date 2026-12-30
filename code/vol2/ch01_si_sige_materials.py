"""
Chapter 1 — Silicon and Silicon-Germanium Materials (Project P3 Core)
Volume II, Part I | Q-MAT: Building Affordable Quantum Computers

What this script computes and verifies:
  1. Diamond-cubic Si lattice density, nearest-neighbor bond length, and
     Dismukes et al. (1964) Vegard's law with bowing for relaxed Si_{1-x}Ge_x.
  2. Biaxial strain (eps_parallel, eps_perp) and biaxial stress (sigma_parallel)
     for tensile-strained Si on relaxed Si_{1-x}Ge_x (001) using 300 K elastic
     stiffness constants (C11, C12, C44).
  3. Matthews-Blakeslee (1974) equilibrium critical thickness h_c(x) solved
     self-consistently for both:
       - uncapped single strained layer (1 misfit interface, 8*pi factor)
       - capped/buried quantum well (2 misfit interfaces, 4*pi factor)
     for 60-degree dislocations on {111} slip planes in (001) diamond cubic.
  4. Conduction-band Delta_2 vs. Delta_4 valley splitting in tensile-strained
     Si(001) via Van de Walle (1989) uniaxial shear deformation potential Xi_u.
  5. Phenomenological Klemens-like Si_{1-x}Ge_x thermal conductivity slump
     kappa(x) pinned to 300 K Si/Ge endpoints and relative alloy-scattering
     mobility degradation scaling [x(1-x)]^-1.
  6. Nuclear-spin bath hyperfine dephasing envelope (T2* ~ f_29^-1/2) and
     normalized 28Si enriched mass savings (epitaxial layer vs. 725 um bulk).
  7. Toy 1D Fourier-overlap model comparing abrupt, diffused, and Ge wiggle-well
     interface profiles for valley-splitting enhancement.
  8. Exports four strictly opaque RGB PNG figures (>= 300 DPI) to
     ../content/figures/.

Dependencies:
  numpy, scipy, matplotlib, Pillow
"""

from pathlib import Path
import numpy as np
from scipy.optimize import brentq
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from PIL import Image

FIG_DIR = Path(__file__).resolve().parent / "outputs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Classic Q-MAT interior textbook palette (NO green/terracotta — reserved for covers)
NAVY = "#0B192C"
TEAL = "#0F4C5C"
AMBER = "#B45309"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"
GRID_COL = "#CBD5E1"
RED_ACC = "#991B1B"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.titlecolor": NAVY,
    "axes.labelsize": 8.8,
    "axes.labelcolor": NAVY,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "axes.edgecolor": SLATE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})


def save_opaque_rgb_png(fig, path: Path, dpi: int = 300):
    """Save figure as strictly opaque RGB PNG at >= 300 DPI (zero alpha channel)."""
    fig.savefig(path, dpi=dpi, facecolor="white", transparent=False)
    plt.close(fig)
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        rgb.save(path, format="PNG", dpi=(dpi, dpi), optimize=True)
    # Quick assertion for audit safety
    with Image.open(path) as check:
        assert check.mode == "RGB", f"Expected RGB mode, got {check.mode}"
        xdpi, ydpi = check.info.get("dpi", (0, 0))
        assert round(xdpi) >= 300 and round(ydpi) >= 300, f"Low DPI: {(xdpi, ydpi)}"
    print(f"  [SAVED] {path.name} ({check.size[0]}x{check.size[1]} px, RGB, {round(xdpi)} DPI)")


# ==============================================================================
# VERIFIED MATERIAL CONSTANTS (300 K, literature-sourced)
# ==============================================================================
# Lattice constants (Angstroms): Dismukes, Ekstrom & Paff (1964), DOI 10.1021/j100792a049
A_SI = 5.4310        # A (Si, 300 K)
A_GE = 5.6579        # A (Ge, 300 K; note Dismukes fit uses 5.431 + 0.200*x + 0.027*x^2 = 5.658)
# Quadratic bowing formula in syllabus: a(x) = (1-x)*a_Si + x*a_Ge - b*x*(1-x)
# With Dismukes coefficients a(x) = 5.431 + 0.200*x + 0.027*x^2:
#   note linear interpolation is 5.431 + 0.227*x, and 0.200*x + 0.027*x^2 = 0.227*x - 0.027*x*(1-x)
#   so b_vegard = +0.027 A (positive bowing parameter reduces a(x) slightly below straight line!)
BOWING_A = 0.027     # A

# Elastic stiffness constants at 300 K (GPa)
C11_SI, C12_SI, C44_SI = 165.8, 63.9, 79.6
C11_GE, C12_GE, C44_GE = 128.5, 48.3, 66.8

# Uniaxial shear deformation potential for Si Delta valleys (Van de Walle 1989, PRB 39, 1871)
XI_U_SI = 9.16       # eV

# Room-temp thermal conductivity anchors (W / (m*K))
KAPPA_SI_300 = 148.0
KAPPA_GE_300 = 60.0

# Diamond-cubic Si structural metrics
N_ATOMS_CELL = 8
a_si_m = A_SI * 1e-10
d_nn_si_A = (np.sqrt(3.0) / 4.0) * A_SI
n_si_m3 = N_ATOMS_CELL / (a_si_m**3)

print("=== 1. Diamond-Cubic Silicon Structural Verification ===")
print(f"  a_Si = {A_SI:.4f} A | d_NN = {d_nn_si_A:.4f} A | n_Si = {n_si_m3:.4e} m^-3 ({n_si_m3*1e-6:.4e} cm^-3)")


def a_sige(x):
    """Dismukes et al. (1964) relaxed Si_{1-x}Ge_x lattice constant (A)."""
    return (1.0 - x) * A_SI + x * A_GE - BOWING_A * x * (1.0 - x)


def c11_sige(x):
    return (1.0 - x) * C11_SI + x * C11_GE


def c12_sige(x):
    return (1.0 - x) * C12_SI + x * C12_GE


def strain_si_on_sige(x):
    """In-plane and out-of-plane biaxial strain for Si(001) on relaxed Si_{1-x}Ge_x."""
    eps_par = (a_sige(x) - A_SI) / A_SI
    eps_perp = -2.0 * (C12_SI / C11_SI) * eps_par
    # Biaxial stress sigma_par = (C11 + C12 - 2*C12^2/C11) * eps_par  (GPa)
    M_biax = C11_SI + C12_SI - 2.0 * (C12_SI**2) / C11_SI
    sig_par = M_biax * eps_par
    return eps_par, eps_perp, sig_par


def delta2_delta4_splitting_meV(x):
    """Energy splitting E(Delta_4) - E(Delta_2) in meV for tensile-strained Si(001)."""
    eps_par, eps_perp, _ = strain_si_on_sige(x)
    return XI_U_SI * (eps_par - eps_perp) * 1e3


def matthews_blakeslee_hc_nm(misfit_abs, a_film_A, c11, c12, capped=False):
    """
    Self-consistent Matthews-Blakeslee (1974) equilibrium critical thickness (nm)
    for 60-degree dislocations on {111} slip planes in (001) diamond cubic.
      cos(alpha) = 0.5 (60 deg between Burgers vector b and dislocation line)
      cos(lambda) = 0.5 (angle between b and in-plane perpendicular to line)
      nu = C12 / (C11 + C12)
      Single uncapped layer: prefactor b / (8*pi*|f|)
      Buried/capped QW (2 interfaces): prefactor b / (4*pi*|f|)
    """
    if misfit_abs <= 1e-6:
        return np.nan
    b_nm = (a_film_A * 0.1) / np.sqrt(2.0)  # Burgers vector magnitude |b| = a/sqrt(2) in nm
    nu = c12 / (c11 + c12)
    cos_alpha = 0.5
    cos_lambda = 0.5
    denom_pi = 4.0 * np.pi if capped else 8.0 * np.pi
    pref = (b_nm / (denom_pi * misfit_abs)) * (1.0 - nu * cos_alpha**2) / ((1.0 + nu) * cos_lambda)

    def residual(h):
        return h - pref * (np.log(h / b_nm) + 1.0)

    # Find root strictly above b_nm where ln(h/b)+1 > 0
    h_lo = b_nm * 0.6
    h_hi = 1e5
    try:
        return brentq(residual, h_lo, h_hi, xtol=1e-6)
    except ValueError:
        return np.nan


# Print key reference values at x = 0.30 (standard Si/SiGe spin-qubit platform)
x_ref = 0.30
a_ref = a_sige(x_ref)
ep_ref, ez_ref, sp_ref = strain_si_on_sige(x_ref)
dE_val_ref = delta2_delta4_splitting_meV(x_ref)
hc_unc_ref = matthews_blakeslee_hc_nm(abs(ep_ref), A_SI, C11_SI, C12_SI, capped=False)
hc_cap_ref = matthews_blakeslee_hc_nm(abs(ep_ref), A_SI, C11_SI, C12_SI, capped=True)
nu_si = C12_SI / (C11_SI + C12_SI)

print("\n=== 2. Strained Si on Relaxed Si_{0.7}Ge_{0.3} (001) ===")
print(f"  a(x=0.30) = {a_ref:.4f} A (linear Vegard: {(1-x_ref)*A_SI + x_ref*A_GE:.4f} A)")
print(f"  eps_parallel = +{ep_ref*100:.3f}% | eps_perp = {ez_ref*100:.3f}% | nu_Si = {nu_si:.4f}")
print(f"  sigma_parallel = +{sp_ref:.3f} GPa (biaxial tensile)")
print(f"  Delta_2 - Delta_4 splitting = {dE_val_ref:.1f} meV")
print(f"  Matthews-Blakeslee h_c (uncapped single layer) = {hc_unc_ref:.2f} nm")
print(f"  Matthews-Blakeslee h_c (capped/buried QW)      = {hc_cap_ref:.2f} nm")

# ==============================================================================
# FIGURE 12.1 — VEGARD'S LAW, BIAXIAL STRAIN, THERMAL SLUMP & ALLOY SCATTERING
# ==============================================================================
x_grid = np.linspace(0.0, 1.0, 300)
a_lin = (1.0 - x_grid) * A_SI + x_grid * A_GE
a_bow = a_sige(x_grid)
ep_arr, ez_arr, _ = strain_si_on_sige(x_grid)

# Phenomenological thermal resistance model capturing strong mass-disorder scattering
# 1/kappa(x) = (1-x)/kappa_Si + x/kappa_Ge + C_alloy * x * (1-x)
# Calibrated to match the well-known 300 K slump (~8.5 W/mK near x=0.5)
C_alloy_therm = 0.42  # (m*K)/W phenomenological disorder coefficient for visual model
kappa_model = 1.0 / ((1.0 - x_grid) / KAPPA_SI_300 + x_grid / KAPPA_GE_300 + C_alloy_therm * x_grid * (1.0 - x_grid))
k_30 = float(1.0 / ((1.0 - 0.3) / KAPPA_SI_300 + 0.3 / KAPPA_GE_300 + C_alloy_therm * 0.3 * 0.7))
k_50 = float(1.0 / (0.5 / KAPPA_SI_300 + 0.5 / KAPPA_GE_300 + C_alloy_therm * 0.25))
print("\n=== 3. Phenomenological Thermal Conductivity Model (300 K) ===")
print(f"  x=0.00: {KAPPA_SI_300:.1f} | x=0.30: {k_30:.2f} | x=0.50: {k_50:.2f} | x=1.00: {KAPPA_GE_300:.1f} W/(m*K)")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.85))
fig.subplots_adjust(wspace=0.32)

# Panel (a): Lattice constant + Vegard deviation
ax1.plot(x_grid, a_bow, color=NAVY, lw=2.1, label="Dismukes et al. (1964) bowed")
ax1.plot(x_grid, a_lin, color=AMBER, lw=1.4, ls="--", label="Linear Vegard's law")
ax1.axvline(0.30, color=TEAL, lw=1.0, ls=":", alpha=0.8)
ax1.scatter([0.30], [a_ref], color=TEAL, s=42, zorder=5)
ax1.annotate(f"Si$_{{0.7}}$Ge$_{{0.3}}$\n{a_ref:.4f} $\\AA$",
             xy=(0.30, a_ref), xytext=(0.36, 5.455),
             fontsize=7.6, color=TEAL, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9))
ax1.set_xlabel("Germanium mole fraction $x$ in Si$_{1-x}$Ge$_x$")
ax1.set_ylabel(r"Relaxed lattice constant $a_{\mathrm{SiGe}}$ ($\mathrm{\AA}$)")
ax1.set_title("(a) Lattice Constant & Bowing (300 K)")
ax1.grid(True, color=GRID_COL, lw=0.5, ls="--", alpha=0.7)
ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=7.6)

# Secondary y-axis: tensile strain in Si(001) on relaxed Si_{1-x}Ge_x
ax1r = ax1.twinx()
ax1r.spines["top"].set_visible(False)
ax1r.spines["right"].set_color(RED_ACC)
ax1r.plot(x_grid, ep_arr * 100.0, color=RED_ACC, lw=1.3, ls="-.", label=r"$\epsilon_\parallel$ (Si on SiGe)")
ax1r.set_ylabel(r"Si in-plane strain $\epsilon_\parallel$ (%)", color=RED_ACC)
ax1r.tick_params(axis="y", colors=RED_ACC)
ax1r.set_ylim(-0.05, 4.55)

# Panel (b): Thermal conductivity slump + normalized alloy-scattering mobility factor
ax2.plot(x_grid, kappa_model, color=NAVY, lw=2.1, label=r"$\kappa(x)$ disorder model [COMP]")
# Anchor literature markers [EXP]
ax2.scatter([0.0, 1.0], [KAPPA_SI_300, KAPPA_GE_300], color=NAVY, s=46, zorder=5, label="Pure Si / Ge [EXP]")
# Literature band near x=0.3 and x=0.5 (8–10 W/mK)
ax2.errorbar([0.30, 0.50], [9.0, 8.25], yerr=[[1.0, 0.25], [1.0, 0.25]],
             fmt="s", color=TEAL, markersize=5, capsize=3.5, lw=1.2, zorder=6,
             label="Alloy lit. range (8–10 W/m·K)")
ax2.set_xlabel("Germanium mole fraction $x$ in Si$_{1-x}$Ge$_x$")
ax2.set_ylabel(r"Thermal conductivity $\kappa$ (W$\cdot$m$^{-1}\cdot$K$^{-1}$)")
ax2.set_title("(b) Thermal Conductivity Slump (300 K)")
ax2.set_ylim(0, 165)
ax2.grid(True, color=GRID_COL, lw=0.5, ls="--", alpha=0.7)
ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=7.2)

# Inset showing alloy scattering mobility scaling 1 / [x(1-x)] normalized at x=0.3
x_in = np.linspace(0.05, 0.95, 180)
mu_rel = (0.3 * 0.7) / (x_in * (1.0 - x_in))
ax_in = ax2.inset_axes([0.34, 0.36, 0.43, 0.34])
ax_in.plot(x_in, mu_rel, color=AMBER, lw=1.5)
ax_in.scatter([0.30, 0.50], [1.0, (0.3 * 0.7) / 0.25], color=TEAL, s=20, zorder=5)
ax_in.set_title(r"$\mu_{\mathrm{alloy}}/\mu_{0.3}$", fontsize=7.0, pad=2, color=NAVY)
ax_in.set_xlabel("$x$", fontsize=6.8, labelpad=1)
ax_in.set_ylim(0, 4.8)
ax_in.tick_params(labelsize=6.5)
ax_in.grid(True, color=GRID_COL, lw=0.4, ls=":")
ax_in.set_facecolor(LIGHT_BG)

save_opaque_rgb_png(fig, FIG_DIR / "fig12_1_sige_vegard_and_thermal.png")

# ==============================================================================
# FIGURE 12.2 — MATTHEWS-BLAKESLEE CRITICAL THICKNESS & VALLEY SPLITTING
# ==============================================================================
x_hc = np.linspace(0.05, 1.0, 200)
hc_si_unc = np.array([matthews_blakeslee_hc_nm(abs(strain_si_on_sige(x)[0]), A_SI, C11_SI, C12_SI, False) for x in x_hc])
hc_si_cap = np.array([matthews_blakeslee_hc_nm(abs(strain_si_on_sige(x)[0]), A_SI, C11_SI, C12_SI, True) for x in x_hc])
# Compressively strained Si_{1-x}Ge_x grown on bulk Si(001) substrate
hc_sige_unc = np.array([
    matthews_blakeslee_hc_nm(abs((A_SI - a_sige(x)) / a_sige(x)), a_sige(x), c11_sige(x), c12_sige(x), False)
    for x in x_hc
])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.85))
fig.subplots_adjust(wspace=0.28)

ax1.semilogy(x_hc, hc_si_cap, color=NAVY, lw=2.1, label="Buried Si QW (capped, 2 interfaces)")
ax1.semilogy(x_hc, hc_si_unc, color=TEAL, lw=1.9, ls="--", label="Uncapped Si on Si$_{1-x}$Ge$_x$ (1 interface)")
ax1.semilogy(x_hc, hc_sige_unc, color=AMBER, lw=1.5, ls="-.", label="Uncapped Si$_{1-x}$Ge$_x$ on Si (1 interface)")

# Highlight typical 8–10 nm quantum-well window at x = 0.30
ax1.axvline(0.30, color=SLATE, lw=0.9, ls=":")
ax1.fill_between([0.27, 0.33], 8.0, 10.0, color=TEAL, alpha=0.22, label="Typical 8–10 nm QW design")
ax1.scatter([0.30, 0.30], [hc_unc_ref, hc_cap_ref], color=[TEAL, NAVY], s=38, zorder=5)
ax1.annotate(f"Capped: {hc_cap_ref:.1f} nm", xy=(0.30, hc_cap_ref), xytext=(0.38, 34.0),
             fontsize=7.3, color=NAVY, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.8))
ax1.annotate(f"Single: {hc_unc_ref:.1f} nm", xy=(0.30, hc_unc_ref), xytext=(0.11, 2.7),
             fontsize=7.3, color=TEAL, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.8))

ax1.set_xlabel("Germanium mole fraction $x$")
ax1.set_ylabel("Equilibrium critical thickness $h_c$ (nm)")
ax1.set_title("(a) Matthews–Blakeslee Critical Thickness")
ax1.set_xlim(0.05, 0.85)
ax1.set_ylim(1.0, 250.0)
ax1.grid(True, which="both", color=GRID_COL, lw=0.45, ls="--", alpha=0.7)
ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=6.9)

# Panel (b): Conduction-band Delta_2 vs Delta_4 valley splitting
x_vs = np.linspace(0.0, 0.50, 200)
dE_vs = delta2_delta4_splitting_meV(x_vs)
ax2.plot(x_vs, dE_vs, color=NAVY, lw=2.1, label=r"$E_{\Delta_4} - E_{\Delta_2} = \Xi_u(\epsilon_\parallel - \epsilon_\perp)$")
ax2.axvline(0.30, color=TEAL, lw=1.0, ls=":")
ax2.scatter([0.30], [dE_val_ref], color=TEAL, s=46, zorder=5)
ax2.annotate(f"x = 0.30:\n{dE_val_ref:.0f} meV\n(» k$_B$T, E$_Z$)",
             xy=(0.30, dE_val_ref), xytext=(0.11, 225.0),
             fontsize=7.6, color=TEAL, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9))
ax2.fill_between(x_vs, 0, dE_vs, color=TEAL, alpha=0.07)

# Clean mini energy-level schematic inside panel (b)
ax_sch = ax2.inset_axes([0.52, 0.14, 0.43, 0.36])
ax_sch.set_xlim(0, 10)
ax_sch.set_ylim(0, 6)
ax_sch.axis("off")
ax_sch.add_patch(FancyBboxPatch((0.2, 0.2), 9.6, 5.6, boxstyle="round,pad=0.2",
                                facecolor=LIGHT_BG, edgecolor=GRID_COL, lw=0.8))
# Unstrained 6-fold
ax_sch.plot([1.0, 3.6], [3.0, 3.0], color=SLATE, lw=2.6)
ax_sch.text(2.3, 3.45, "6× deg.\n(bulk Si)", ha="center", va="bottom", fontsize=6.2, color=SLATE)
# Strained 4 + 2
ax_sch.plot([6.2, 8.8], [4.3, 4.3], color=AMBER, lw=2.2)
ax_sch.text(7.5, 4.65, r"4× $\Delta_4$ (in-plane)", ha="center", va="bottom", fontsize=6.0, color=AMBER)
ax_sch.plot([6.2, 8.8], [1.5, 1.5], color=TEAL, lw=2.6)
ax_sch.text(7.5, 0.55, r"2× $\Delta_2$ ($\pm k_z$)", ha="center", va="bottom", fontsize=6.2, color=TEAL, fontweight="bold")
# Connecting dashed lines
ax_sch.plot([3.6, 6.2], [3.0, 4.3], color=GRID_COL, lw=0.9, ls="--")
ax_sch.plot([3.6, 6.2], [3.0, 1.5], color=GRID_COL, lw=0.9, ls="--")
ax_sch.annotate("", xy=(5.6, 4.2), xytext=(5.6, 1.6),
                arrowprops=dict(arrowstyle="<->", color=NAVY, lw=0.9))
ax_sch.text(5.35, 2.9, r"$\Delta E$", ha="right", va="center", fontsize=6.1, color=NAVY, fontweight="bold")

ax2.set_xlabel("Relaxed buffer Ge fraction $x$ (Si$_{1-x}$Ge$_x$)")
ax2.set_ylabel(r"Valley splitting $E_{\Delta_4} - E_{\Delta_2}$ (meV)")
ax2.set_title(r"(b) Strain-Induced $\Delta_2$–$\Delta_4$ Splitting (Si, $\Xi_u = 9.16$ eV)")
ax2.set_xlim(0.0, 0.50)
ax2.set_ylim(0, 340)
ax2.grid(True, color=GRID_COL, lw=0.5, ls="--", alpha=0.7)
ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=7.4)

save_opaque_rgb_png(fig, FIG_DIR / "fig12_2_strain_critical_thickness.png")

# ==============================================================================
# FIGURE 12.3 — 28Si NUCLEAR-SPIN T2* SCALING & EPI VS BULK MASS ECONOMICS
# ==============================================================================
f_nat = 0.0468  # IUPAC representative natural abundance of 29Si (4.68%)
f_grid = np.logspace(-5, np.log10(0.10), 250)
t2_gain = np.sqrt(f_nat / f_grid)  # Overhauser hyperfine limit: T2* ~ f_29^(-1/2)

# Enrichment grade markers
grades = [
    ("Natural Si\n(4.68%)", 0.0468, AMBER),
    ("800 ppm\n(99.92% $^{28}$Si)", 800e-6, TEAL),
    ("50 ppm\n(99.995% $^{28}$Si)", 50e-6, NAVY),
]

# Mass per 300 mm wafer vs epi-layer thickness
diam_m = 0.300
area_m2 = np.pi * (diam_m / 2.0)**2
rho_si = 2329.0  # kg/m^3 (bulk crystalline Si at 300 K)
t_bulk_um = 725.0  # standard 300 mm SEMI wafer thickness
t_um_grid = np.logspace(-2, np.log10(t_bulk_um), 250)  # 10 nm to 725 um
mass_g = area_m2 * (t_um_grid * 1e-6) * rho_si * 1e3
mass_bulk_g = area_m2 * (t_bulk_um * 1e-6) * rho_si * 1e3
mass_100nm_g = area_m2 * (0.100 * 1e-6) * rho_si * 1e3
mass_1um_g = area_m2 * (1.0 * 1e-6) * rho_si * 1e3

print("\n=== 4. 28Si Isotopic Enrichment & Mass Savings (300 mm wafer) ===")
print(f"  T2* hyperfine gain at 800 ppm: {np.sqrt(f_nat / 800e-6):.2f}x | at 50 ppm: {np.sqrt(f_nat / 50e-6):.2f}x")
print(f"  Bulk 725 um Si mass: {mass_bulk_g:.2f} g | 1 um epi: {mass_1um_g:.4f} g | 100 nm epi: {mass_100nm_g:.5f} g")
print(f"  Mass ratio (725 um bulk / 100 nm epi) = {mass_bulk_g / mass_100nm_g:,.0f}x")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.85))
fig.subplots_adjust(wspace=0.30)

ax1.loglog(f_grid * 100.0, t2_gain, color=NAVY, lw=2.1, label=r"Hyperfine limit $T_2^* \propto f_{29}^{-1/2}$")
for label, frac, col in grades:
    g = np.sqrt(f_nat / frac)
    ax1.scatter([frac * 100.0], [g], color=col, s=52, zorder=6)
ax1.annotate("Natural Si\n(4.68%, 1×)", xy=(4.68, 1.0), xytext=(1.1, 0.48),
             fontsize=7.1, color=AMBER, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=AMBER, lw=0.8))
ax1.annotate(f"800 ppm\n({np.sqrt(f_nat/800e-6):.2f}× gain)", xy=(0.08, np.sqrt(f_nat/800e-6)), xytext=(0.18, 13.0),
             fontsize=7.1, color=TEAL, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.8))
ax1.annotate(f"50 ppm\n({np.sqrt(f_nat/50e-6):.2f}× gain)", xy=(0.005, np.sqrt(f_nat/50e-6)), xytext=(0.009, 52.0),
             fontsize=7.1, color=NAVY, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.8))
ax1.text(0.0014, 2.2, "Note: Upper bound for\nhyperfine bath only;\ncharge noise & spectral\ndiffusion cap real $T_2^*$.",
         fontsize=6.6, color=SLATE, bbox=dict(boxstyle="round,pad=0.3", facecolor=LIGHT_BG, edgecolor=GRID_COL))

ax1.set_xlabel(r"Residual $^{29}$Si isotopic fraction $f_{29}$ (%)")
ax1.set_ylabel(r"Relative hyperfine $T_2^* / T_{2,\mathrm{nat}}^*$")
ax1.set_title(r"(a) Hyperfine Dephasing Scaling vs. $^{29}$Si Bath")
ax1.set_xlim(1e-3, 10.0)
ax1.set_ylim(0.35, 110.0)
ax1.grid(True, which="both", color=GRID_COL, lw=0.45, ls="--", alpha=0.7)
ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=7.2)

# Panel (b): Enriched Si mass per 300 mm wafer (log-log)
ax2.loglog(t_um_grid, mass_g, color=TEAL, lw=2.2, label="300 mm wafer $^{28}$Si mass")
pts_t = [0.01, 0.1, 1.0, 725.0]
pts_m = [area_m2 * (t * 1e-6) * rho_si * 1e3 for t in pts_t]
ax2.scatter(pts_t, pts_m, color=[TEAL, NAVY, AMBER, RED_ACC], s=48, zorder=6)
ax2.annotate(f"10 nm QW\n{pts_m[0]*1e3:.2f} mg", xy=(0.01, pts_m[0]), xytext=(0.025, 0.0005),
             fontsize=7.0, color=TEAL, fontweight="bold", arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.8))
ax2.annotate(f"100 nm epi\n{pts_m[1]*1e3:.1f} mg\n(7,250× less!)", xy=(0.1, pts_m[1]), xytext=(0.35, 0.003),
             fontsize=7.0, color=NAVY, fontweight="bold", arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.8))
ax2.annotate(f"1 µm epi\n{pts_m[2]:.3f} g", xy=(1.0, pts_m[2]), xytext=(2.8, 0.03),
             fontsize=7.0, color=AMBER, fontweight="bold", arrowprops=dict(arrowstyle="->", color=AMBER, lw=0.8))
ax2.annotate(f"Bulk 725 µm\n{pts_m[3]:.1f} g", xy=(725.0, pts_m[3]), xytext=(35.0, 120.0),
             fontsize=7.0, color=RED_ACC, fontweight="bold", arrowprops=dict(arrowstyle="->", color=RED_ACC, lw=0.8))

ax2.set_xlabel(r"Enriched $^{28}$Si layer thickness $t_{\mathrm{epi}}$ ($\mu$m)")
ax2.set_ylabel("Enriched Si mass per 300 mm wafer (g)")
ax2.set_title(r"(b) Epitaxial vs. Bulk $^{28}$Si Mass Scaling")
ax2.set_xlim(0.007, 1200.0)
ax2.set_ylim(2e-4, 400.0)
ax2.grid(True, which="both", color=GRID_COL, lw=0.45, ls="--", alpha=0.7)
ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=7.2)

save_opaque_rgb_png(fig, FIG_DIR / "fig12_3_isotopic_enrichment_cost_and_t2.png")

# ==============================================================================
# FIGURE 12.4 — Si/SiGe STACK SCHEMATIC & WIGGLE-WELL VALLEY-SPLITTING MODEL
# ==============================================================================
# Compute 1D effective-mass Fourier overlap toy model for valley splitting E_VS
# Silicon conduction-band minimum position along [001]: k_0 = 0.85 * (2*pi / a_Si)
k0 = 0.85 * (2.0 * np.pi / A_SI)  # rad / A
lam_wiggle_A = np.pi / k0        # oscillation wavelength matching 2*k0 (~3.19 A! wait check!)
# Let's print lam_wiggle_A carefully!
lam_wiggle_nm = lam_wiggle_A * 0.1
print("\n=== 5. Wiggle-Well Spatial Period Check ===")
print(f"  k_0 = 0.85*(2*pi/a_Si) = {k0:.4f} rad/A | 2*k_0 = {2*k0:.4f} rad/A")
print(f"  Period matching 2*k_0 = 2*pi/(2*k_0) = pi/k_0 = {lam_wiggle_A:.3f} A ({lam_wiggle_nm:.4f} nm)")
# Note: in reciprocal lattice, aliasing / Umklapp gives k_z_alias = 2*pi/a_Si - k_0 = 0.15*(2*pi/a_Si)
# so the *aliased* beating wavelength for 2*(2*pi/a_Si - k_0) = 0.30*(2*pi/a_Si) is a_Si/0.30 = 18.1 A = 1.81 nm!
k_umklapp = (2.0 * np.pi / A_SI) - k0
lam_alias_A = np.pi / k_umklapp
print(f"  Aliased (Umklapp) period for 2*(2*pi/a_Si - k_0): {lam_alias_A:.2f} A ({lam_alias_A*0.1:.3f} nm) — matches ~1.8 nm wiggle well!")

# Exact Fourier-envelope decay of a sigmoidal Si/Si_{0.7}Ge_{0.3} barrier interface:
#   x_bar(z) = (x0/2) * [1 + tanh(2*z/w)]  -->  dx/dz = (x0/w) * sech^2(2*z/w)
#   Fourier transform at wavevector q_eff = 2*(2*pi/a_Si - k0) yields:
#     S(w) = (pi * w * q_eff / 4) / sinh(pi * w * q_eff / 4)
# For a Ge wiggle well inside the QW (McJunkin et al., 2022) with small Ge amplitude A_w,
# the periodic bulk modulation contributes an interface-width-independent term A_w * |<cos>|.
# Here we evaluate the ratio directly for an illustrative Fang-Howard-like envelope
# pressed against the top interface (characteristic thickness ~2 nm):
q_eff_A = 2.0 * k_umklapp   # rad / A  (0.30 * 2*pi / a_Si = 0.3471 rad/A = 3.471 rad/nm)
w_nm = np.linspace(0.01, 2.2, 240)
w_A = w_nm * 10.0
arg = (np.pi * w_A * q_eff_A) / 4.0
env_decay = np.where(arg < 1e-4, 1.0, arg / np.sinh(arg))

# Reference amplitude comparison (illustrative toy model normalized to abrupt barrier w->0)
# Using interface gradient weight vs. coherent 5% Ge wiggle-well floor (~0.55x of abrupt step)
wig_floor = 0.55
vs_curve_plain = env_decay
vs_curve_wig = np.sqrt(env_decay**2 + wig_floor**2)   # quadrature (general relative phase)
vs_curve_wig_coh = env_decay + wig_floor               # constructive phase limit (upper envelope)

print(f"  Envelope S(w): w=0.1 nm -> {env_decay[np.argmin(np.abs(w_nm-0.1))]:.3f} | "
      f"w=0.8 nm -> {env_decay[np.argmin(np.abs(w_nm-0.8))]:.3f} | "
      f"w=1.5 nm -> {env_decay[np.argmin(np.abs(w_nm-1.5))]:.3f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.10))
fig.subplots_adjust(wspace=0.25)

# Panel (a): Engineering cross-section of Si/SiGe heterostructure stack
ax1.set_xlim(0, 10)
ax1.set_ylim(0, 10)
ax1.axis("off")
ax1.set_title("(a) Si/SiGe Quantum-Well Stack & Band Alignment", pad=8)

layers = [
    (0.30, 1.35, "#94A3B8", "Si(001) Substrate (CZ / High-$R$ FZ)", "white", 6.2),
    (1.65, 1.85, "#64748B", "Linearly Graded Si$_{1-x}$Ge$_x$ Buffer\n($x: 0 \\to 0.30$, ~2–4 $\\mu$m, CMP)", "white", 6.2),
    (3.50, 1.25, TEAL, "Relaxed Si$_{0.7}$Ge$_{0.3}$ Virtual Substrate\n(low TDD target, constant $x=0.30$)", "white", 6.2),
    (4.75, 0.85, AMBER, "", "white", 6.2),
    (5.60, 1.22, TEAL, "Si$_{0.7}$Ge$_{0.3}$ Top Spacer (~30–50 nm)\n(separates e$^-$ from oxide traps)", "white", 6.1),
    (6.82, 0.50, "#CBD5E1", "Si Cap (1–2 nm) + Oxide (Al$_2$O$_3$/SiO$_2$)", NAVY, 5.7),
]
for y0, h, col, label, tcol, fsz in layers:
    ax1.add_patch(Rectangle((0.25, y0), 6.25, h, facecolor=col, edgecolor="white", lw=1.0))
    if label:
        ax1.text(3.375, y0 + h * 0.5, label, ha="center", va="center", fontsize=fsz, color=tcol, fontweight="bold")

# Strained 28Si QW text positioned cleanly with dots flanking left & right (ZERO overlap!)
ax1.text(3.375, 5.34, "Strained $^{28}$Si QW (8–10 nm, $\\epsilon_\\parallel=+1.15\\%$)",
         ha="center", va="center", fontsize=5.85, color="white", fontweight="bold")
for dx in [2.15, 4.60]:
    ax1.scatter([dx], [4.97], s=68, color="white", edgecolors=NAVY, lw=1.1, zorder=6)
    ax1.text(dx, 4.97, "e$^-$", ha="center", va="center", fontsize=4.9, color=NAVY, fontweight="bold", zorder=7)
ax1.annotate("", xy=(4.25, 4.97), xytext=(2.50, 4.97),
             arrowprops=dict(arrowstyle="<->", color="white", lw=0.8, ls="--"))
ax1.text(3.375, 4.99, "$J$", ha="center", va="bottom", fontsize=5.4, color="white", fontweight="bold")

# Plunger gates on top
for gx, glbl in [(1.35, "B1"), (2.36, "P1"), (3.375, "J"), (4.39, "P2"), (5.40, "B2")]:
    ax1.add_patch(FancyBboxPatch((gx - 0.33, 7.42), 0.66, 0.50, boxstyle="round,pad=0.04",
                                 facecolor=NAVY, edgecolor="white", lw=0.7))
    ax1.text(gx, 7.67, glbl, ha="center", va="center", fontsize=6.2, color="white", fontweight="bold")
ax1.text(3.375, 8.28, "Nanoscale Gates (50–100 nm pitch)", ha="center", fontsize=6.1, color=NAVY, fontweight="bold")

# Right column mini band-alignment diagrams: Type-II vs Type-I
ax1.add_patch(FancyBboxPatch((6.80, 4.75), 3.00, 3.65, boxstyle="round,pad=0.12",
                             facecolor=LIGHT_BG, edgecolor=GRID_COL, lw=0.8))
ax1.text(8.30, 8.08, "Type-II: Si/SiGe", ha="center", fontsize=6.6, color=NAVY, fontweight="bold")
ax1.text(8.30, 7.70, "(e$^-$ confined in Si)", ha="center", fontsize=5.6, color=TEAL)
ax1.plot([7.02, 7.78, 7.78, 8.82, 8.82, 9.58], [7.22, 7.22, 6.70, 6.70, 7.22, 7.22], color=NAVY, lw=1.5)
ax1.text(7.32, 7.34, "$E_c$", fontsize=5.6, color=NAVY)
ax1.plot([7.02, 7.78, 7.78, 8.82, 8.82, 9.58], [5.65, 5.65, 5.18, 5.18, 5.65, 5.65], color=AMBER, lw=1.5)
ax1.text(7.32, 5.77, "$E_v$", fontsize=5.6, color=AMBER)
ax1.scatter([8.30], [6.88], s=26, color=TEAL, zorder=5)
ax1.text(8.30, 6.38, "e$^-$ well", ha="center", fontsize=5.5, color=TEAL)

ax1.add_patch(FancyBboxPatch((6.80, 0.30), 3.00, 3.65, boxstyle="round,pad=0.12",
                             facecolor=LIGHT_BG, edgecolor=GRID_COL, lw=0.8))
ax1.text(8.30, 3.65, "Type-I: Ge/SiGe", ha="center", fontsize=6.6, color=NAVY, fontweight="bold")
ax1.text(8.30, 3.27, "(h$^+$ confined in Ge)", ha="center", fontsize=5.6, color=AMBER)
ax1.plot([7.02, 7.78, 7.78, 8.82, 8.82, 9.58], [2.80, 2.80, 2.30, 2.30, 2.80, 2.80], color=NAVY, lw=1.5)
ax1.text(7.32, 2.92, "$E_c$", fontsize=5.6, color=NAVY)
ax1.plot([7.02, 7.78, 7.78, 8.82, 8.82, 9.58], [1.02, 1.02, 1.52, 1.52, 1.02, 1.02], color=AMBER, lw=1.5)
ax1.text(7.32, 1.14, "$E_v$", fontsize=5.6, color=AMBER)
ax1.scatter([8.30], [1.35], s=26, facecolors="none", edgecolors=AMBER, lw=1.5, zorder=5)
ax1.text(8.30, 0.68, "h$^+$ well", ha="center", fontsize=5.5, color=AMBER)

# Panel (b): Analytical Fourier-envelope sensitivity to interface diffusion + wiggle-well concept
ax2.semilogy(w_nm, vs_curve_plain, color=NAVY, lw=2.2, label=r"Standard interface: $S(w) = (\pi w q / 4)/\sinh(\pi w q / 4)$")
ax2.semilogy(w_nm, vs_curve_wig, color=AMBER, lw=2.0, ls="--", label="With bulk Ge wiggle-well floor [COMP concept]")
ax2.fill_between(w_nm, vs_curve_wig, vs_curve_wig_coh, color=AMBER, alpha=0.14, label="Relative phase range (quadrature to in-phase)")
ax2.axhline(wig_floor, color=AMBER, lw=0.8, ls=":", alpha=0.7)

ax2.axvline(0.15, color=TEAL, lw=0.9, ls=":")
ax2.axvline(1.00, color=RED_ACC, lw=0.9, ls=":")
ax2.text(0.18, 0.28, "Sharp\n(~0.15 nm)", fontsize=6.6, color=TEAL, fontweight="bold")
ax2.text(1.03, 0.14, "Interdiffused\n(~1.0 nm)", fontsize=6.6, color=RED_ACC, fontweight="bold")
ax2.text(1.30, 0.66, "Wiggle-well\nbulk floor", fontsize=6.2, color=AMBER, fontweight="bold")

ax2.set_xlabel("Interface transition width $w$ (nm, 12%–88% tanh)")
ax2.set_ylabel(r"Normalized valley splitting $|E_{\mathrm{VS}}| / |E_{\mathrm{VS}}(w\to 0)|$")
ax2.set_title("(b) Interface Sharpness & Wiggle-Well Model [COMP]")
ax2.set_xlim(0.0, 2.20)
ax2.set_ylim(0.025, 2.3)
ax2.grid(True, which="both", color=GRID_COL, lw=0.45, ls="--", alpha=0.7)
ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=6.6)

save_opaque_rgb_png(fig, FIG_DIR / "fig12_4_heterostructure_and_valley_physics.png")

print("\nAll Chapter 1 figures generated and verified successfully!")
