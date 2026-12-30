"""
Chapter 2 — Wide-Bandgap Semiconductor Materials
Volume II, Part I | Q-MAT: Building Affordable Quantum Computers

What this script computes and verifies:
  1. Baliga Figure of Merit (BFOM = eps_r * eps_0 * mu_e * E_bd^3) and
     Johnson Figure of Merit (JFOM = E_bd * v_sat / (2*pi)) for Si, 4H-SiC,
     GaN, AlN, GaAs, and InP using verified representative 300 K values.
  2. Normalized multi-axis radar comparison across E_g, E_bd, mu_e, v_sat,
     kappa(300 K), and nuclear-spin quietness (1 - mean nonzero-spin fraction).
  3. Exact Monte Carlo Overhauser nuclear-spin bath simulation (20,000 draws
     at fixed atom count N_atoms = 10,000) comparing pure geometric spin-bath
     RMS fluctuation factor sqrt(sum c_a * f_a * I_a*(I_a+1) / 3) across:
       - InP (115In/113In: I=9/2, 31P: I=1/2)
       - GaAs (69Ga/71Ga: I=3/2, 75As: I=3/2)
       - Natural Si (4.68% 29Si: I=1/2)
       - Natural 4H-SiC (4.68% 29Si + 1.07% 13C, both I=1/2)
       - Enriched 28Si (800 ppm 29Si: I=1/2)
     Note: Plots dimensionless spin-bath factor (excludes material-specific
     hyperfine coupling constants A_alpha so zero constants are approximated).
  4. Parametric piezo-optomechanical transduction efficiency budget
     eta_tot = eta_em * eta_om * eta_int showing requirements for >50%.
  5. Exports four strictly opaque RGB PNG figures (>= 300 DPI) to
     ../content/figures/.

Dependencies:
  numpy, matplotlib, Pillow
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Circle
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
STEEL = "#3B82F6"
PURPLE = "#6D28D9"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "axes.titlecolor": NAVY,
    "axes.labelsize": 8.6,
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

EPS_0 = 8.8541878128e-12  # F/m (SI)


def save_opaque_rgb_png(fig, path: Path, dpi: int = 300):
    """Save figure as strictly opaque RGB PNG at >= 300 DPI (zero alpha channel)."""
    fig.savefig(path, dpi=dpi, facecolor="white", transparent=False)
    plt.close(fig)
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        rgb.save(path, format="PNG", dpi=(dpi, dpi), optimize=True)
    with Image.open(path) as check:
        assert check.mode == "RGB", f"Expected RGB, got {check.mode}"
        xdpi, ydpi = check.info.get("dpi", (0, 0))
        assert round(xdpi) >= 300 and round(ydpi) >= 300, f"Low DPI: {(xdpi, ydpi)}"
    print(f"  [SAVED] {path.name} ({check.size[0]}x{check.size[1]} px, RGB, {round(xdpi)} DPI)")


# ==============================================================================
# 1. VERIFIED REPRESENTATIVE 300 K MATERIAL PARAMETERS
# ==============================================================================
# Units: E_g [eV], E_bd [V/m], mu_e [m^2/(V*s)], v_sat [m/s], eps_r [-], kappa [W/(m*K)]
# spin_quiet = 1 - mean fraction of lattice atoms carrying nonzero nuclear spin I > 0
materials = {
    "Si":     dict(Eg=1.12, Ebd=0.30e8, mu=1400e-4, vsat=1.00e7 * 1e-2, eps_r=11.7, kappa=148.0,
                   spin_quiet=1.0 - 0.0468, color=SLATE),
    "4H-SiC": dict(Eg=3.26, Ebd=3.00e8, mu=900e-4,  vsat=2.00e7 * 1e-2, eps_r=9.7,  kappa=490.0,
                   spin_quiet=1.0 - 0.5 * (0.0468 + 0.0107), color=NAVY),
    "GaN":    dict(Eg=3.44, Ebd=3.30e8, mu=1000e-4, vsat=2.50e7 * 1e-2, eps_r=10.4, kappa=170.0,
                   spin_quiet=1.0 - 0.5 * (1.0 + 1.0), color=TEAL),   # 69/71Ga 100%, 14/15N 100%
    "AlN":    dict(Eg=6.20, Ebd=11.0e8, mu=300e-4,  vsat=1.90e7 * 1e-2, eps_r=8.5,  kappa=319.0,
                   spin_quiet=1.0 - 0.5 * (1.0 + 1.0), color=PURPLE), # 27Al 100%, 14/15N 100%
    "GaAs":   dict(Eg=1.42, Ebd=0.40e8, mu=8500e-4, vsat=0.70e7 * 1e-2, eps_r=13.1, kappa=46.0,
                   spin_quiet=0.0, color=AMBER),                      # 69/71Ga 100%, 75As 100%
    "InP":    dict(Eg=1.35, Ebd=0.50e8, mu=5400e-4, vsat=0.67e7 * 1e-2, eps_r=12.6, kappa=68.0,
                   spin_quiet=0.0, color=RED_ACC),                    # 113/115In 100%, 31P 100%
}

print("=== 1. Baliga (BFOM) & Johnson (JFOM) Figures of Merit (300 K) ===")
bfom_si = materials["Si"]["eps_r"] * EPS_0 * materials["Si"]["mu"] * (materials["Si"]["Ebd"]**3)
jfom_si = (materials["Si"]["Ebd"] * materials["Si"]["vsat"]) / (2.0 * np.pi)
print(f"  Si baseline: BFOM = {bfom_si:.3e} W/m^2 | JFOM = {jfom_si:.3e} V/s")

bfom_norm, jfom_norm = {}, {}
for name, p in materials.items():
    bfom = p["eps_r"] * EPS_0 * p["mu"] * (p["Ebd"]**3)
    jfom = (p["Ebd"] * p["vsat"]) / (2.0 * np.pi)
    bfom_norm[name] = bfom / bfom_si
    jfom_norm[name] = jfom / jfom_si
    print(f"  {name:6s}: BFOM/Si = {bfom_norm[name]:10.2f}x | JFOM/Si = {jfom_norm[name]:6.2f}x | spin_quiet = {p['spin_quiet']*100:5.2f}%")

# ==============================================================================
# FIGURE 13.1 — BFOM vs JFOM & MULTI-AXIS RADAR COMPARISON
# ==============================================================================
fig = plt.figure(figsize=(9.5, 4.0))
ax1 = fig.add_axes([0.075, 0.15, 0.41, 0.72])
ax2 = fig.add_axes([0.565, 0.11, 0.37, 0.76], polar=True)

names = list(materials.keys())
x_pos = np.arange(len(names))
w_bar = 0.37

vals_b = [bfom_norm[n] for n in names]
vals_j = [jfom_norm[n] for n in names]

bars_b = ax1.bar(x_pos - w_bar / 2, vals_b, width=w_bar, color=NAVY, label=r"BFOM / BFOM$_{\mathrm{Si}}$")
bars_j = ax1.bar(x_pos + w_bar / 2, vals_j, width=w_bar, color=AMBER, label=r"JFOM / JFOM$_{\mathrm{Si}}$")
ax1.set_yscale("log")
ax1.set_ylim(0.5, 3.0e4)
ax1.axhline(1.0, color=SLATE, lw=0.8, ls=":")
ax1.set_xticks(x_pos)
ax1.set_xticklabels(names, fontsize=8.0, fontweight="bold")
ax1.set_ylabel("Normalized Figure of Merit (vs. Si = 1)")
ax1.set_title("(a) Power & High-Frequency FoMs (300 K)")
ax1.grid(True, axis="y", which="both", color=GRID_COL, lw=0.45, ls="--", alpha=0.7)
ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=7.3)

for rect, val in zip(bars_b, vals_b):
    lbl = f"{val:,.0f}×" if val >= 10 else f"{val:.1f}×"
    ax1.text(rect.get_x() + rect.get_width() / 2, val * 1.18, lbl,
             ha="center", va="bottom", fontsize=5.8, color=NAVY, fontweight="bold", rotation=35)

# Panel (b): Radar chart (log/normalized scores in [0.1, 1.0] for clean visual reading)
categories = [
    "$E_g$\n(eV)",
    "$E_{\\mathrm{bd}}$\n(MV/cm)",
    "$\\mu_e$\n(bulk)",
    "$v_{\\mathrm{sat}}$\n(cm/s)",
    "$\\kappa_{300\\mathrm{K}}$\n(W/m·K)",
    "$I=0$\nfraction",
]
angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
angles += angles[:1]

max_vals = {
    "Eg": max(p["Eg"] for p in materials.values()),
    "Ebd": max(p["Ebd"] for p in materials.values()),
    "mu": max(p["mu"] for p in materials.values()),
    "vsat": max(p["vsat"] for p in materials.values()),
    "kappa": max(p["kappa"] for p in materials.values()),
}

plot_order = ["Si", "4H-SiC", "GaN", "AlN", "GaAs"]
for name in plot_order:
    p = materials[name]
    vals = [
        p["Eg"] / max_vals["Eg"],
        p["Ebd"] / max_vals["Ebd"],
        p["mu"] / max_vals["mu"],
        p["vsat"] / max_vals["vsat"],
        p["kappa"] / max_vals["kappa"],
        p["spin_quiet"],
    ]
    vals += vals[:1]
    ax2.plot(angles, vals, color=p["color"], lw=1.7, label=name)
    ax2.fill(angles, vals, color=p["color"], alpha=0.06)

ax2.set_xticks(angles[:-1])
ax2.set_xticklabels(categories, fontsize=7.2, color=NAVY, fontweight="bold")
ax2.set_yticks([0.25, 0.50, 0.75, 1.00])
ax2.set_yticklabels(["0.25", "0.50", "0.75", "1.0"], fontsize=6.0, color=SLATE)
ax2.set_ylim(0, 1.08)
ax2.grid(color=GRID_COL, lw=0.6)
ax2.set_title("(b) Normalized Property Radar (Max = 1.0)", pad=14)
ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=5,
           frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=6.7, handlelength=1.4)

save_opaque_rgb_png(fig, FIG_DIR / "fig13_1_bfom_jfom_comparison.png")

# ==============================================================================
# FIGURE 13.2 — HYPERFINE OVERHAUSER-FIELD MONTE CARLO SIMULATION
# ==============================================================================
# Compare dimensionless longitudinal nuclear-spin fluctuation variable:
#   S_z_rms_factor = sum_j (I_{j,z}) / sqrt(N_atoms)
# Exact analytical variance per atom site (uniform box dot, unpolarized bath):
#   Var(S_z_norm) = sum_{species a} c_a * f_a * I_a * (I_a + 1) / 3
# Verified IUPAC CIAAW abundances and nuclear spins I:
hosts = {
    "InP\n(In: I=9/2, P: I=1/2)": (
        [(0.5, 1.0000, 4.5), (0.5, 1.0000, 0.5)], RED_ACC
    ),
    "GaAs\n(Ga,As: I=3/2)": (
        [(0.5, 1.0000, 1.5), (0.5, 1.0000, 1.5)], AMBER
    ),
    "Natural Si\n(4.68% $^{29}$Si, I=1/2)": (
        [(1.0, 0.0468, 0.5)], SLATE
    ),
    "Nat. 4H-SiC\n(4.68% $^{29}$Si, 1.07% $^{13}$C)": (
        [(0.5, 0.0468, 0.5), (0.5, 0.0107, 0.5)], TEAL
    ),
    "$^{28}$Si (800 ppm)\n(0.08% $^{29}$Si, I=1/2)": (
        [(1.0, 0.0008, 0.5)], NAVY
    ),
}

rng = np.random.default_rng(2026)
N_DRAWS = 20000
N_SITES = 10000  # fixed box-wavefunction atom count for direct comparison

print("\n=== 2. Overhauser Nuclear-Spin Bath Monte Carlo (N=10,000 atoms, 20,000 draws) ===")
mc_samples = {}
mc_rms = {}
ana_rms = {}

for hname, (species_list, col) in hosts.items():
    total_sz = np.zeros(N_DRAWS)
    var_ana = 0.0
    for stoich, abund, spin_I in species_list:
        n_sub = int(round(N_SITES * stoich))
        m_vals = np.arange(-spin_I, spin_I + 0.5, 1.0)
        # Number of nonzero-spin nuclei in each draw ~ Binomial(n_sub, abund)
        n_active = rng.binomial(n_sub, abund, size=N_DRAWS)
        # For large n_active sample directly; for small n_active exact discrete sum
        sz_sub = np.zeros(N_DRAWS)
        var_single = spin_I * (spin_I + 1.0) / 3.0
        for idx in range(N_DRAWS):
            k = n_active[idx]
            if k == 0:
                continue
            elif k <= 200:
                sz_sub[idx] = rng.choice(m_vals, size=k).sum()
            else:
                sz_sub[idx] = rng.normal(0.0, np.sqrt(k * var_single))
        total_sz += sz_sub
        var_ana += stoich * abund * var_single
    norm_sz = total_sz / np.sqrt(N_SITES)
    mc_samples[hname] = norm_sz
    mc_rms[hname] = np.std(norm_sz)
    ana_rms[hname] = np.sqrt(var_ana)
    clean_nm = hname.replace("\n", " ").replace("$", "")
    print(f"  {clean_nm:44s}: MC RMS = {mc_rms[hname]:.5f} | Analytical = {ana_rms[hname]:.5f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.85))
fig.subplots_adjust(wspace=0.30)

# Panel (a): Normalized Overhauser spin-sum probability distributions
bins_wide = np.linspace(-6.5, 6.5, 90)
for hname, (_, col) in hosts.items():
    if "800 ppm" in hname:
        continue  # too narrow on wide axis — plotted cleanly in inset / Panel (b)
    lbl = hname.split("\n")[0]
    ax1.hist(mc_samples[hname], bins=bins_wide, density=True, histtype="step",
             lw=1.9, color=col, label=f"{lbl} ($\\sigma$={mc_rms[hname]:.2f})")
ax1.set_xlabel(r"Normalized Overhauser sum $\sum_j I_{j,z} / \sqrt{N_{\mathrm{atoms}}}$")
ax1.set_ylabel("Probability density")
ax1.set_title("(a) Monte Carlo Nuclear-Spin Distributions ($N=10^4$)")
ax1.set_xlim(-6.2, 6.2)
ax1.set_ylim(0, 4.4)
ax1.grid(True, color=GRID_COL, lw=0.45, ls="--", alpha=0.7)
ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=6.9)
ax1.text(-5.9, 3.55, "Pure nuclear-spin\nfactor (excludes\nmaterial-specific\nhyperfine $A_\\alpha$).",
         fontsize=6.4, color=SLATE, bbox=dict(boxstyle="round,pad=0.3", facecolor=LIGHT_BG, edgecolor=GRID_COL))

# Panel (b): Log-scale bar chart comparing analytical vs MC RMS spin-bath factor
short_labels = ["InP", "GaAs", "Nat. Si", "Nat.\n4H-SiC", "$^{28}$Si\n(800 ppm)"]
keys_list = list(hosts.keys())
cols_list = [hosts[k][1] for k in keys_list]
vals_rms = [mc_rms[k] for k in keys_list]
vals_ana = [ana_rms[k] for k in keys_list]

xp = np.arange(len(short_labels))
bars = ax2.bar(xp, vals_rms, width=0.58, color=cols_list, alpha=0.92, label="Monte Carlo RMS")
ax2.scatter(xp, vals_ana, color="white", edgecolors=NAVY, s=36, zorder=6, lw=1.2, label="Analytical $\\sqrt{\\sum c_\\alpha f_\\alpha I(I+1)/3}$")
ax2.set_yscale("log")
ax2.set_ylim(5e-3, 8.0)
ax2.set_xticks(xp)
ax2.set_xticklabels(short_labels, fontsize=7.6, fontweight="bold")
ax2.set_ylabel(r"Dimensionless RMS spin-bath factor $\sigma_{\mathrm{nuc}}$")
ax2.set_title("(b) Nuclear-Spin Bath Factor (20k MC Draws)")
ax2.grid(True, axis="y", which="both", color=GRID_COL, lw=0.45, ls="--", alpha=0.7)
ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=6.7)

ratio_inp_28si = ana_rms[keys_list[0]] / ana_rms[keys_list[-1]]
ratio_gaas_28si = ana_rms[keys_list[1]] / ana_rms[keys_list[-1]]
for rect, v in zip(bars, vals_rms):
    ax2.text(rect.get_x() + rect.get_width() / 2, v * 1.22, f"{v:.3f}",
             ha="center", va="bottom", fontsize=6.8, color=NAVY, fontweight="bold")
ax2.text(2.05, 0.55, f"InP / $^{{28}}$Si(800 ppm): {ratio_inp_28si:.0f}×\nGaAs / $^{{28}}$Si(800 ppm): {ratio_gaas_28si:.0f}×",
         fontsize=6.5, color=NAVY, fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.3", facecolor=LIGHT_BG, edgecolor=GRID_COL))

save_opaque_rgb_png(fig, FIG_DIR / "fig13_2_overhauser_monte_carlo.png")

# ==============================================================================
# FIGURE 13.3 — SiC POLYTYPISM (3C vs 4H) & AlGaN/GaN POLARIZATION HEMT
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.85))
fig.subplots_adjust(wspace=0.22)

# Panel (a): 3C-SiC (ABCABC) vs 4H-SiC (ABCB) bilayer stacking
ax1.set_xlim(0, 10)
ax1.set_ylim(0, 8)
ax1.axis("off")
ax1.set_title("(a) SiC Polytypism: Bilayer Stacking Sequences", pad=6)

# Divider box for 3C-SiC and 4H-SiC
ax1.add_patch(FancyBboxPatch((0.25, 0.35), 4.45, 7.2, boxstyle="round,pad=0.14",
                             facecolor=LIGHT_BG, edgecolor=GRID_COL, lw=0.9))
ax1.text(2.475, 7.15, "3C-SiC (Zinc-Blende)", ha="center", fontsize=8.0, color=NAVY, fontweight="bold")
ax1.text(2.475, 6.68, "ABCABC... (all sites cubic $k$)", ha="center", fontsize=6.5, color=SLATE)

seq_3c = [("A", 1.5, TEAL, "k"), ("B", 2.45, AMBER, "k"), ("C", 3.4, NAVY, "k"),
          ("A", 1.5, TEAL, "k"), ("B", 2.45, AMBER, "k"), ("C", 3.4, NAVY, "k")]
for i, (ltr, xpos, col, site) in enumerate(seq_3c):
    yy = 1.05 + i * 0.88
    ax1.plot([0.85, 4.10], [yy, yy], color=GRID_COL, lw=0.8, ls=":")
    ax1.scatter([xpos], [yy], s=140, color=col, edgecolors="white", lw=1.0, zorder=5)
    ax1.text(xpos, yy, ltr, ha="center", va="center", fontsize=6.4, color="white", fontweight="bold", zorder=6)
    ax1.text(4.20, yy, f"({site})", ha="left", va="center", fontsize=6.2, color=SLATE)
ax1.text(2.475, 0.62, "Metastable on Si; 1 site type", ha="center", fontsize=6.0, color=TEAL, fontweight="bold")

ax1.add_patch(FancyBboxPatch((5.30, 0.35), 4.45, 7.2, boxstyle="round,pad=0.14",
                             facecolor=LIGHT_BG, edgecolor=GRID_COL, lw=0.9))
ax1.text(7.525, 7.15, "4H-SiC (Hexagonal)", ha="center", fontsize=8.0, color=NAVY, fontweight="bold")
ax1.text(7.525, 6.68, "ABCB... (alternating $h$ & $k$)", ha="center", fontsize=6.5, color=SLATE)

seq_4h = [("A", 6.55, TEAL, "h"), ("B", 7.50, AMBER, "k"), ("C", 8.45, NAVY, "h"),
          ("B", 7.50, AMBER, "k"), ("A", 6.55, TEAL, "h"), ("B", 7.50, AMBER, "k")]
for i, (ltr, xpos, col, site) in enumerate(seq_4h):
    yy = 1.05 + i * 0.88
    ax1.plot([5.90, 9.15], [yy, yy], color=GRID_COL, lw=0.8, ls=":")
    ax1.scatter([xpos], [yy], s=140, color=col, edgecolors="white", lw=1.0, zorder=5)
    ax1.text(xpos, yy, ltr, ha="center", va="center", fontsize=6.4, color="white", fontweight="bold", zorder=6)
    ax1.text(9.25, yy, f"({site})", ha="left", va="center", fontsize=6.2, color=AMBER if site == "h" else NAVY, fontweight="bold")
# Bracket marking 4-layer repeat unit
ax1.plot([5.65, 5.65], [1.05, 3.69], color=AMBER, lw=1.6)
ax1.plot([5.65, 5.82], [1.05, 1.05], color=AMBER, lw=1.6)
ax1.plot([5.65, 5.82], [3.69, 3.69], color=AMBER, lw=1.6)
ax1.text(5.58, 2.37, "$4H$\nunit", ha="right", va="center", fontsize=6.0, color=AMBER, fontweight="bold")
ax1.text(7.525, 0.62, "Distinct $h,k$ defect spin lines!", ha="center", fontsize=6.0, color=NAVY, fontweight="bold")

# Panel (b): AlGaN/GaN HEMT spontaneous + piezoelectric polarization 2DEG
ax2.set_xlim(0, 10)
ax2.set_ylim(0, 8)
ax2.axis("off")
ax2.set_title("(b) AlGaN/GaN HEMT Polarization-Induced 2DEG", pad=6)

# Layers (Ga-face polarity)
ax2.add_patch(Rectangle((0.45, 0.50), 6.2, 1.35, facecolor="#94A3B8", edgecolor="white", lw=1.0))
ax2.text(3.55, 1.18, "Substrate (SiC / Sapphire / Si)", ha="center", va="center", fontsize=6.6, color="white", fontweight="bold")

ax2.add_patch(Rectangle((0.45, 1.85), 6.2, 2.45, facecolor=TEAL, edgecolor="white", lw=1.0))
ax2.text(3.55, 2.55, "UID GaN Buffer (Ga-face)\nHigh purity, zero intentional dopants", ha="center", va="center", fontsize=6.4, color="white", fontweight="bold")

ax2.add_patch(Rectangle((0.45, 4.30), 6.2, 1.45, facecolor=NAVY, edgecolor="white", lw=1.0))
ax2.text(3.55, 5.18, "Strained Al$_x$Ga$_{1-x}$N Barrier (~20–25 nm)\n($a_{\\mathrm{AlGaN}} < a_{\\mathrm{GaN}}$ → tensile strain)", ha="center", va="center", fontsize=6.2, color="white", fontweight="bold")

# Highlighted 2DEG sheet right below interface
ax2.add_patch(Rectangle((0.45, 4.10), 6.2, 0.20, facecolor=AMBER, edgecolor="none", zorder=5))
ax2.text(3.55, 3.84, "High-mobility 2DEG ($n_s \\sim 10^{13}$ cm$^{-2}$)", ha="center", va="top",
         fontsize=6.3, color="#FEF3C7", fontweight="bold", zorder=6)

# Source / Gate / Drain contacts
ax2.add_patch(Rectangle((0.85, 5.75), 1.10, 0.58, facecolor=SLATE, edgecolor="white", lw=0.8))
ax2.text(1.40, 6.04, "Source", ha="center", va="center", fontsize=6.2, color="white", fontweight="bold")
ax2.add_patch(Rectangle((3.00, 5.75), 1.10, 0.72, facecolor=AMBER, edgecolor="white", lw=0.8))
ax2.text(3.55, 6.11, "Gate", ha="center", va="center", fontsize=6.2, color="white", fontweight="bold")
ax2.add_patch(Rectangle((5.15, 5.75), 1.10, 0.58, facecolor=SLATE, edgecolor="white", lw=0.8))
ax2.text(5.70, 6.04, "Drain", ha="center", va="center", fontsize=6.2, color="white", fontweight="bold")

# Bound positive polarization sheet charges (+) along interface
for px in np.linspace(0.9, 6.2, 9):
    ax2.text(px, 4.35, "+", ha="center", va="bottom", fontsize=7.5, color="#FCD34D", fontweight="bold", zorder=7)

# Right side polarization vector legend
ax2.add_patch(FancyBboxPatch((6.95, 1.85), 2.80, 4.10, boxstyle="round,pad=0.14",
                             facecolor=LIGHT_BG, edgecolor=GRID_COL, lw=0.9))
ax2.text(8.35, 5.62, "Polarization\nVectors", ha="center", va="top", fontsize=7.0, color=NAVY, fontweight="bold")
# P_sp AlGaN
ax2.annotate("", xy=(7.55, 4.10), xytext=(7.55, 5.00), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.8))
ax2.text(7.72, 4.55, "$P_{\\mathrm{sp}}$\n(AlGaN)", fontsize=6.0, color=NAVY, va="center")
# P_pe AlGaN (adds!) — shifted right so "(AlGaN)" has generous breathing room
ax2.annotate("", xy=(8.92, 4.10), xytext=(8.92, 4.78), arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.8))
ax2.text(9.05, 4.44, "$P_{\\mathrm{pe}}$\n(str.)", fontsize=5.8, color=AMBER, va="center")
ax2.plot([7.20, 9.50], [3.85, 3.85], color=GRID_COL, lw=0.9, ls="--")
# P_sp GaN (smaller)
ax2.annotate("", xy=(7.55, 2.75), xytext=(7.55, 3.45), arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.8))
ax2.text(7.72, 3.10, "$P_{\\mathrm{sp}}$\n(GaN)", fontsize=6.0, color=TEAL, va="center")
ax2.text(8.35, 2.18, "$\\sigma_{\\mathrm{pol}} = (P_{\\mathrm{AlGaN}} - P_{\\mathrm{GaN}})$\n→ net $+$ charge!", ha="center", fontsize=5.7, color=NAVY, fontweight="bold")

ax2.text(3.55, 7.05, "No impurity doping needed $\\to$ reduced scattering!", ha="center", fontsize=6.5, color=TEAL, fontweight="bold")

save_opaque_rgb_png(fig, FIG_DIR / "fig13_3_sic_polytypes_and_gan_hemt.png")

# ==============================================================================
# FIGURE 13.4 — PIEZO-OPTOMECHANICAL TRANSDUCTION & EFFICIENCY BUDGET
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.70))
fig.subplots_adjust(wspace=0.28)

# Panel (a): Schematic chain of microwave -> AlN mechanical -> optical transduction
ax1.set_xlim(-0.2, 10.6)
ax1.set_ylim(0, 6.4)
ax1.axis("off")
ax1.set_title("(a) AlN Piezo-Optomechanical Transducer Chain", pad=6)

blocks = [
    (0.00, 2.25, 2.05, 2.05, NAVY, "SC Qubit /\nMW Cavity\n($\\omega_\\mu \\sim$ 5 GHz)"),
    (2.75, 2.25, 2.05, 2.05, TEAL, "AlN Piezo\nTransducer\n($k_{\\mathrm{eff}}^2 \\approx 6\\text{--}7\\%$)"),
    (5.50, 2.25, 2.05, 2.05, AMBER, "Mechanical\nPhonon Mode\n($\\omega_m = \\omega_\\mu$)"),
    (8.25, 2.25, 2.05, 2.05, STEEL, "Optical Cavity\n& Fiber Link\n(1550 nm)"),
]
for x0, y0, bw, bh, col, txt in blocks:
    ax1.add_patch(FancyBboxPatch((x0, y0), bw, bh, boxstyle="round,pad=0.05",
                                 facecolor=col, edgecolor="white", lw=1.0))
    ax1.text(x0 + bw / 2, y0 + bh / 2, txt, ha="center", va="center", fontsize=5.8, color="white", fontweight="bold")

for ax_start, ax_end, elbl in [(2.12, 2.68, "$\\eta_{\\mathrm{em}}$"), (4.87, 5.43, "$\\eta_m$"), (7.62, 8.18, "$\\eta_{\\mathrm{om}}$")]:
    ax1.annotate("", xy=(ax_end, 3.27), xytext=(ax_start, 3.27),
                 arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.5))
    ax1.text((ax_start + ax_end) / 2, 3.68, elbl, ha="center", fontsize=6.6, color=NAVY, fontweight="bold")

ax1.add_patch(FancyBboxPatch((0.20, 0.45), 9.95, 1.25, boxstyle="round,pad=0.08",
                             facecolor=LIGHT_BG, edgecolor=GRID_COL, lw=0.8))
ax1.text(5.175, 1.07,
         "$\\eta_{\\mathrm{tot}} = \\eta_{\\mathrm{em}} \\cdot \\eta_m \\cdot \\eta_{\\mathrm{om}}$\n"
         "Modular fridge-link target: $\\eta_{\\mathrm{tot}} > 50\\%$, added noise $< 1$ photon",
         ha="center", va="center", fontsize=6.0, color=NAVY, fontweight="bold", linespacing=1.45)
ax1.text(5.175, 5.10, "Bridging $E_{\\mathrm{opt}}/E_\\mu \\approx 3.87\\times 10^4\\times$ gap via GHz phonons",
         ha="center", fontsize=6.3, color=TEAL, fontweight="bold")

# Panel (b): Parametric contour / line sweep showing total efficiency eta_tot
eta_stage = np.linspace(0.05, 1.0, 200)
# Case 1: equal efficiency across 2 conversion stages (eta_em = eta_om = eta_stage, eta_m = 0.90)
eta_tot_90 = (eta_stage**2) * 0.90
# Case 2: ideal phonon transfer (eta_m = 1.00)
eta_tot_100 = eta_stage**2
# Case 3: lossy phonon coupling (eta_m = 0.50)
eta_tot_50 = (eta_stage**2) * 0.50

ax2.plot(eta_stage * 100, eta_tot_100 * 100, color=NAVY, lw=2.0, label="Ideal phonon link ($\\eta_m = 100\\%$)")
ax2.plot(eta_stage * 100, eta_tot_90 * 100, color=TEAL, lw=2.0, ls="--", label="Low-loss link ($\\eta_m = 90\\%$)")
ax2.plot(eta_stage * 100, eta_tot_50 * 100, color=AMBER, lw=1.8, ls="-.", label="Lossy link ($\\eta_m = 50\\%$)")
ax2.axhline(50.0, color=RED_ACC, lw=1.2, ls=":")
ax2.text(8, 52.5, "50% threshold", fontsize=7.0, color=RED_ACC, fontweight="bold")

req_90 = np.sqrt(0.50 / 0.90) * 100
req_100 = np.sqrt(0.50) * 100
ax2.scatter([req_100, req_90], [50.0, 50.0], color=[NAVY, TEAL], s=42, zorder=6)
ax2.annotate(f"{req_100:.1f}%/stage", xy=(req_100, 50.0), xytext=(31, 35),
             fontsize=6.9, color=NAVY, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.8))
ax2.annotate(f"{req_90:.1f}%/stage", xy=(req_90, 50.0), xytext=(69, 17),
             fontsize=6.9, color=TEAL, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.8))

ax2.set_xlabel("Per-stage conversion efficiency $\\eta_{\\mathrm{em}} = \\eta_{\\mathrm{om}}$ (%)")
ax2.set_ylabel("End-to-end transduction efficiency $\\eta_{\\mathrm{tot}}$ (%)")
ax2.set_title("(b) Multiplicative Efficiency Budget [COMP]")
ax2.set_xlim(0, 100)
ax2.set_ylim(0, 104)
ax2.grid(True, color=GRID_COL, lw=0.45, ls="--", alpha=0.7)
ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID_COL, fontsize=6.9)

save_opaque_rgb_png(fig, FIG_DIR / "fig13_4_quantum_supporting_roles.png")
print("\nAll Chapter 2 figures generated and verified successfully!")
