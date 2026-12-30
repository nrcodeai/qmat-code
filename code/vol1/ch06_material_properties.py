"""
Chapter 6 — Engineering Material Properties and Selection Basics
Volume I, Part I | Q-MAT: Engineering Affordable Quantum Computers

What this script does:
  1. Computes thin-film residual stress and wafer bow via Stoney's equation (1909)
     across SEMI M1 Si(100) standard wafers (100, 150, 200, 300 mm).
  2. Computes differential thermal contraction (Delta L / L) and resulting
     biaxial thermal mismatch stress when cooling from 293 K to 4 K.
  3. Evaluates Residual Resistivity Ratio (RRR = rho(293 K) / rho(4 K)) and
     Matthiessen-rule cryogenic resistivity curves (illustrative textbook model).
  4. Runs Pareto-dominance screening on an indicative cryogenic substrate table
     (strictly tagged: literature ranges / illustrative screening scores).
  5. Exports three publication-quality PNG figures to ../content/figures/.

Installation:
  pip install numpy matplotlib
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Arc, FancyArrowPatch

FIG_DIR = Path(__file__).resolve().parent / "outputs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
})

# ==============================================================================
# 1. STONEY'S EQUATION & SEMI M1 Si(100) WAFERS
# ==============================================================================
# Single-crystal Si(100): E = 130 GPa, nu = 0.28 => B_100 = E/(1-nu) = 180.56 GPa
E_SI_100 = 130.0e9        # Pa
NU_SI_100 = 0.28          # dimensionless
B_SI_100 = E_SI_100 / (1.0 - NU_SI_100)  # Pa (~180.56 GPa)

SEMI_WAFERS = [
    ("100 mm", 0.100, 525e-6),
    ("150 mm", 0.150, 675e-6),
    ("200 mm", 0.200, 725e-6),
    ("300 mm", 0.300, 775e-6),
]

def stoney_stress(t_s, t_f, R, R0=np.inf, B_s=B_SI_100):
    """Return thin-film residual stress (Pa) from substrate curvature."""
    return (B_s * t_s**2) / (6.0 * t_f) * (1.0 / R - 1.0 / R0)

def wafer_bow_from_stress(sigma_f, D, t_s, t_f, B_s=B_SI_100):
    """Approximate center bow delta = D^2 / (8 R) for small curvature (m)."""
    inv_R = (6.0 * t_f * sigma_f) / (B_s * t_s**2)
    return (D**2 / 8.0) * inv_R

print("=== 1. Stoney Equation Verification (SEMI M1 Si(100)) ===")
print(f"Biaxial modulus B_100 = E/(1-nu) = {B_SI_100/1e9:.2f} GPa")
t_f_ex = 500e-9   # 500 nm film
sigma_ex = -300e6 # -300 MPa compressive thermal oxide example
for label, D, t_s in SEMI_WAFERS:
    bow_um = wafer_bow_from_stress(sigma_ex, D, t_s, t_f_ex) * 1e6
    R_m = (B_SI_100 * t_s**2) / (6.0 * t_f_ex * abs(sigma_ex))
    print(f"  {label} (t_s={t_s*1e6:.0f} um), t_f=500 nm, sigma=-300 MPa: "
          f"|R|={R_m:.1f} m, bow={bow_um:+.2f} um")

# Direct worked example for Ch. 6 text:
# 100 mm wafer (t_s = 525 um), t_f = 1.0 um, initially flat (R0 = inf), R = 25 m
sig_worked = stoney_stress(525e-6, 1.0e-6, 25.0)
bow_worked = (0.100**2) / (8.0 * 25.0) * 1e6
print(f"  Worked example (100 mm, t_s=525 um, t_f=1.0 um, R=25 m): "
      f"sigma_f = {sig_worked/1e6:.2f} MPa, bow = {bow_worked:.1f} um")

# ==============================================================================
# 2. CRYOGENIC THERMAL CONTRACTION (293 K -> 4 K) & DIFFERENTIAL STRAIN
# ==============================================================================
# Positive values = fractional contraction (L_293 - L_4) / L_293 (in %)
# Compiled indicative literature ranges [EXP-ARCHIVE] (NIST / Ekin / Swenson 1983)
contraction_data = [
    ("Fused Silica\n(grade-dep.)", 0.015),   # ~0.015% (NTE below ~160 K; OH-dependent)
    ("Silicon\n(single crystal)", 0.022),    # ~0.022% (Swenson 1983)
    ("Sapphire\n(α-Al₂O₃, avg)", 0.070),     # ~0.06–0.08% (anisotropic)
    ("304 Stainless\nSteel", 0.300),         # ~0.30%
    ("OFHC Copper\n(C10100)", 0.326),        # ~0.32–0.33%
    ("Al 6061-T6\nAlloy", 0.415),            # ~0.41–0.42%
]

print("\n=== 2. Differential Thermal Contraction vs. Silicon (293 K -> 4 K) ===")
eps_si = 0.00022
eps_cu = 0.00326
eps_sap = 0.00070
L_span = 0.100  # 10 cm mount span
print(f"  10 cm span differential shrinkage (OFHC Cu - Si): {(eps_cu - eps_si)*L_span*1e6:.1f} um")
print(f"  10 cm span differential shrinkage (Sapphire - Si): {(eps_sap - eps_si)*L_span*1e6:.1f} um")
# Constrained elastic stress estimate if Sapphire were rigidly bonded to Si (low-T approx)
# Using indicative B_Si ~ 180.5 GPa if thin Si bonded to stiff sapphire, or thin film stress
delta_eps_sap_si = eps_sap - eps_si
print(f"  Constrained Si/Sapphire mismatch strain |Δε| = {delta_eps_sap_si*1e4:.2f} × 10⁻⁴")
print(f"  Rigidly bonded thin-film stress estimate (B=180.5 GPa): "
      f"{B_SI_100 * delta_eps_sap_si / 1e6:.1f} MPa")

# ==============================================================================
# 3. RRR & ILLUSTRATIVE MATTHIESSEN RESISTIVITY CURVES
# ==============================================================================
T_arr = np.logspace(np.log10(2.0), np.log10(300.0), 300)
# Simple illustrative Bloch-Grüneisen-like phonon term: proportional to T^5 at low T, T at high T
def phonon_term(T, rho_ph_293, theta_D=310.0):
    raw = (T / theta_D)**5 / (1.0 + (T / theta_D)**4) * theta_D
    raw_293 = (293.0 / theta_D)**5 / (1.0 + (293.0 / theta_D)**4) * theta_D
    return rho_ph_293 * raw / raw_293

rho_cu_293 = 1.68e-8  # Ohm·m (approx room-T Cu resistivity)
rho_cu_300rrr = rho_cu_293 / 300.0 + phonon_term(T_arr, rho_cu_293 * (1 - 1/300))
rho_cu_50rrr  = rho_cu_293 / 50.0  + phonon_term(T_arr, rho_cu_293 * (1 - 1/50))
rho_cuni_293  = 3.7e-7  # Ohm·m (CuNi 70/30 approximate)
rho_cuni      = rho_cuni_293 / 1.1 + phonon_term(T_arr, rho_cuni_293 * (1 - 1/1.1), theta_D=300.0)

print("\n=== 3. RRR Verification ===")
print(f"  Cu (RRR=300): rho(293 K) = {rho_cu_293*1e9:.2f} nOhm·m, rho(4 K) = {rho_cu_293/300*1e9:.3f} nOhm·m")
print(f"  Cu (RRR=50):  rho(293 K) = {rho_cu_293*1e9:.2f} nOhm·m, rho(4 K) = {rho_cu_293/50*1e9:.3f} nOhm·m")
print(f"  CuNi 70/30:   rho(293 K) ≈ {rho_cuni_293*1e9:.0f} nOhm·m, RRR ≈ 1.1")

# ==============================================================================
# 4. PARETO-DOMINANCE SCREENING (CRYOGENIC SUBSTRATE / INTERPOSER)
# ==============================================================================
# Indicative literature/order-of-magnitude values [EXP-ARCHIVE] / illustrative map
# Columns: (name, kappa_4K [W/mK], tan_delta [mK/single-photon order-of-mag], color, marker)
substrates = [
    ("Sapphire (α-Al₂O₃)", 100.0, 2.0e-7,  "#1f77b4", "o"),   # indicative low-loss range ~1e-7–1e-6
    ("HR-Silicon (FZ)",    150.0, 5.0e-7,  "#2ca02c", "s"),   # indicative FZ Si bulk/effective
    ("AlN (ceramic/xtal)",  50.0, 5.0e-5,  "#9467bd", "^"),   # indicative wide-bandgap dielectric
    ("Fused Silica",         0.1, 1.0e-4,  "#ff7f0e", "D"),   # low kappa, higher TLS loss
    ("SiO₂ (thermal ox.)",   0.1, 3.0e-4,  "#8c564b", "v"),   # amorphous oxide benchmark
    ("FR-4 (PCB epoxy)",    0.05, 2.0e-2,  "#d62728", "X"),   # dominated room-T PCB baseline
]

def pareto_frontier(items):
    """Maximize kappa (col 1), minimize tan_delta (col 2)."""
    pareto = []
    for i, a in enumerate(items):
        dominated = False
        for j, b in enumerate(items):
            if i == j:
                continue
            if (b[1] >= a[1] and b[2] <= a[2]) and (b[1] > a[1] or b[2] < a[2]):
                dominated = True
                break
        if not dominated:
            pareto.append(a)
    pareto.sort(key=lambda x: x[1])
    return pareto

p_front = pareto_frontier(substrates)
print("\n=== 4. Pareto-Optimal Cryogenic Substrate Candidates (Indicative Map) ===")
print("  Non-dominated frontier (max κ_4K, min tanδ):")
for s in p_front:
    print(f"    - {s[0]}: κ_4K ≈ {s[1]} W/(m·K), tanδ ≈ {s[2]:.1e}")

# ==============================================================================
# FIGURE 6.1 — Thermal Contraction (293 K -> 4 K) & RRR Resistivity Curves
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.35))

labels = [d[0] for d in contraction_data]
vals = [d[1] for d in contraction_data]
colors = ["#ff7f0e", "#2ca02c", "#1f77b4", "#7f7f7f", "#d62728", "#9467bd"]
y_pos = np.arange(len(labels))
bars = ax1.barh(y_pos, vals, color=colors, height=0.62, edgecolor="#222222", linewidth=0.6)
ax1.set_yticks(y_pos)
ax1.set_yticklabels(labels, fontsize=8.8)
ax1.invert_yaxis()
ax1.set_xlabel(r"Total Linear Contraction $(L_{293\mathrm{K}} - L_{4\mathrm{K}})/L_{293\mathrm{K}}$ (%)")
ax1.set_title("(a) Cryogenic Thermal Contraction (293 K → 4 K)")
ax1.set_xlim(0, 0.50)
ax1.grid(axis="x", linestyle="--", alpha=0.35)
for bar, v in zip(bars, vals):
    ax1.text(v + 0.008, bar.get_y() + bar.get_height() / 2, f"{v:.3f}%",
             va="center", fontsize=8.3, fontweight="bold", color="#222222")
ax1.annotate("≈15× mismatch\n(Cu vs. Si)", xy=(0.326, 4), xytext=(0.24, 1.35),
             fontsize=8.2, color="#b22222", fontweight="bold", ha="center",
             bbox=dict(boxstyle="round,pad=0.25", fc="#fff4f4", ec="#d62728", lw=0.8),
             arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0, connectionstyle="arc3,rad=0.15"))
ax1.text(0.5, -0.21, "Indicative literature ranges [EXP-ARCHIVE] (NIST / Ekin / Swenson 1983)",
         transform=ax1.transAxes, ha="center", fontsize=7.2, color="#555555", style="italic")

ax2.loglog(T_arr, rho_cuni * 1e9, color="#d62728", lw=2.2, ls="-", label="CuNi 70/30 (RRR ≈ 1.1) — coax isolator")
ax2.loglog(T_arr, rho_cu_50rrr * 1e9, color="#ff7f0e", lw=2.0, ls="--", label="OFHC Cu (RRR = 50) — commercial")
ax2.loglog(T_arr, rho_cu_300rrr * 1e9, color="#1f77b4", lw=2.2, ls="-", label="High-purity Cu (RRR = 300) — thermal link")
ax2.axvline(4.0, color="#555555", ls=":", lw=1.0)
ax2.text(4.35, 45.0, "4 K", fontsize=8.2, color="#444444", fontweight="bold")
ax2.annotate("Impurity floor\n(Matthiessen)", xy=(6.5, 0.056), xytext=(18.0, 2.8),
             fontsize=7.9, color="#1f77b4", ha="center",
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#1f77b4", lw=0.8),
             arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.0, connectionstyle="arc3,rad=0.12"))
ax2.set_xlabel("Temperature $T$ (K)")
ax2.set_ylabel(r"Electrical Resistivity $\rho$ (n$\Omega\cdot$m)")
ax2.set_title("(b) Illustrative Resistivity vs. Temperature (RRR)")
ax2.set_xlim(2, 320)
ax2.set_ylim(0.008, 1200)
ax2.grid(True, which="both", linestyle="--", alpha=0.28)
ax2.legend(fontsize=7.7, loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

plt.tight_layout(w_pad=2.5)
fig1_path = FIG_DIR / "fig6_1_cryogenic_contraction_and_rrr.png"
fig.savefig(fig1_path)
plt.close(fig)

# ==============================================================================
# FIGURE 6.2 — Stoney Thin-Film Stress & SEMI M1 Wafer Bow
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3))

# Panel (a): Schematic tensile vs compressive wafer bending
ax1.set_xlim(0, 10)
ax1.set_ylim(-0.05, 6.2)
ax1.axis("off")
ax1.set_title("(a) Thin-Film Stress Sign & Wafer Curvature", pad=12)

# Tensile curve (concave up)
x_c = np.linspace(1.2, 8.8, 100)
y_t_bot = 3.85 + 0.045 * (x_c - 5.0)**2
y_t_mid = y_t_bot + 0.40
y_t_top = y_t_mid + 0.16
ax1.fill_between(x_c, y_t_bot, y_t_mid, color="#cbd5e1", edgecolor="#334155", lw=0.9, label="Si substrate ($t_s$)")
ax1.fill_between(x_c, y_t_mid, y_t_top, color="#2563eb", edgecolor="#1e3a8a", lw=0.8, label="Thin film ($t_f$)")
ax1.text(5.0, 5.26, "Tensile film ($\\sigma_f > 0$): concave UP ($R > 0$)", ha="center", fontsize=8.8, fontweight="bold", color="#1e3a8a")
ax1.annotate("", xy=(2.2, 4.78), xytext=(3.5, 4.62), arrowprops=dict(arrowstyle="<-", color="#1e3a8a", lw=1.3))
ax1.annotate("", xy=(7.8, 4.78), xytext=(6.5, 4.62), arrowprops=dict(arrowstyle="<-", color="#1e3a8a", lw=1.3))
ax1.text(5.0, 3.55, "film pulls inward", ha="center", fontsize=7.6, color="#1e3a8a", style="italic")

# Bow arrow on tensile
ax1.plot([1.2, 8.8], [y_t_top[0], y_t_top[-1]], color="#dc2626", ls="--", lw=0.9)
ax1.annotate("", xy=(5.0, y_t_top[50]), xytext=(5.0, y_t_top[0]),
             arrowprops=dict(arrowstyle="<->", color="#dc2626", lw=1.1))
ax1.text(5.22, 4.77, "$\\delta$", color="#dc2626", fontsize=9.0, fontweight="bold")

# Compressive curve (convex up)
y_c_bot = 2.05 - 0.045 * (x_c - 5.0)**2
y_c_mid = y_c_bot + 0.40
y_c_top = y_c_mid + 0.16
ax1.fill_between(x_c, y_c_bot, y_c_mid, color="#cbd5e1", edgecolor="#334155", lw=0.9)
ax1.fill_between(x_c, y_c_mid, y_c_top, color="#ea580c", edgecolor="#9a3412", lw=0.8)
ax1.text(5.0, 2.94, "Compressive film ($\\sigma_f < 0$): convex UP ($R < 0$)", ha="center", fontsize=8.8, fontweight="bold", color="#9a3412")
ax1.annotate("", xy=(2.1, 2.41), xytext=(3.5, 2.60), arrowprops=dict(arrowstyle="->", color="#9a3412", lw=1.3))
ax1.annotate("", xy=(7.9, 2.41), xytext=(6.5, 2.60), arrowprops=dict(arrowstyle="->", color="#9a3412", lw=1.3))
ax1.text(5.0, 1.72, "film pushes outward", ha="center", fontsize=7.6, color="#9a3412", style="italic")

ax1.text(5.0, 0.72,
         "Stoney formula (valid for $t_f \\ll t_s$):\n"
         "$\\sigma_f = \\dfrac{E_s\\, t_s^2}{6(1-\\nu_s)\\, t_f}\\left(\\dfrac{1}{R} - \\dfrac{1}{R_0}\\right),\\quad \\delta \\approx \\dfrac{D^2}{8R}$",
         ha="center", va="center", fontsize=8.3,
         bbox=dict(boxstyle="round,pad=0.32", fc="#f8fafc", ec="#64748b", lw=0.9))
ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 0.945), ncol=2, fontsize=7.8, frameon=True, facecolor="white", edgecolor="#cbd5e1")

# Panel (b): Calculated bow vs stress for SEMI M1 wafers
sig_MPa = np.linspace(-1000, 1000, 200)
wafer_styles = [
    ("100 mm ($t_s = 525\\ \\mu$m)", 0.100, 525e-6, "#1f77b4", "-"),
    ("200 mm ($t_s = 725\\ \\mu$m)", 0.200, 725e-6, "#2ca02c", "--"),
    ("300 mm ($t_s = 775\\ \\mu$m)", 0.300, 775e-6, "#d62728", "-."),
]
for label, D, t_s, col, ls in wafer_styles:
    bow_um = wafer_bow_from_stress(sig_MPa * 1e6, D, t_s, 500e-9) * 1e6
    ax2.plot(sig_MPa, bow_um, color=col, lw=2.1, ls=ls, label=label)

ax2.axhline(0, color="#666666", lw=0.7)
ax2.axvline(0, color="#666666", lw=0.7)
ax2.axhspan(-50, 50, color="#2ca02c", alpha=0.08, label="Illustrative ±50 µm lithography window")
ax2.set_xlabel("Thin-Film Residual Stress $\\sigma_f$ (MPa)")
ax2.set_ylabel("Wafer Center Bow $\\delta$ (µm)")
ax2.set_title("(b) Wafer Bow for 500 nm Film on Si(100)")
ax2.set_xlim(-1000, 1000)
ax2.set_ylim(-140, 140)
ax2.grid(True, linestyle="--", alpha=0.3)
ax2.legend(fontsize=7.6, loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

plt.tight_layout(w_pad=2.2)
fig2_path = FIG_DIR / "fig6_2_stoney_wafer_curvature.png"
fig.savefig(fig2_path)
plt.close(fig)

# ==============================================================================
# FIGURE 6.3 — Ashby Log-Log Substrate Chart & Multi-Objective Radar Profile
# ==============================================================================
fig = plt.figure(figsize=(10.9, 4.55))
ax1 = fig.add_subplot(1, 2, 1)

# Plot Pareto frontier line first
px = [p[1] for p in p_front]
py = [p[2] for p in p_front]
ax1.loglog(px, py, color="#111827", lw=1.8, ls="--", zorder=2, label="Pareto frontier (non-dominated)")

# Shaded ideal corner (high kappa, low tan_delta)
ax1.fill_between([20, 400], 5e-8, 2.5e-6, color="#10b981", alpha=0.10, zorder=1)
ax1.text(70, 3.6e-6, "Target zone (high κ, low tanδ)", fontsize=7.2, color="#047857",
         fontweight="bold", ha="center", va="bottom",
         bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.80))

label_offsets = {
    "Sapphire (α-Al₂O₃)": (0.72, 0.85, "right"),
    "HR-Silicon (FZ)":    (0.80, 1.95, "center"),
    "AlN (ceramic/xtal)": (0.70, 0.35, "center"),
    "Fused Silica":       (1.35, 0.48, "left"),
    "SiO₂ (thermal ox.)": (1.45, 2.05, "left"),
    "FR-4 (PCB epoxy)":   (1.48, 0.58, "left"),
}

for name, kap, tand, col, mk in substrates:
    ax1.scatter(kap, tand, s=95, color=col, marker=mk, edgecolor="#111827", linewidth=0.7, zorder=4)
    ox, oy, ha = label_offsets[name]
    ax1.text(kap * ox, tand * oy, name, fontsize=7.7, fontweight="bold", color="#1f2937",
             ha=ha, va="center",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.75))

ax1.set_xlim(0.02, 400)
ax1.set_ylim(5e-8, 6e-2)
ax1.set_xlabel("Indicative 4 K Thermal Conductivity $\\kappa$ (W·m$^{-1}$·K$^{-1}$)")
ax1.set_ylabel("Effective Low-T Loss Tangent $\\tan\\delta$ (lower = better)")
ax1.set_title("(a) Ashby Cryogenic Substrate Screening Map")
ax1.grid(True, which="both", linestyle="--", alpha=0.28)
ax1.legend(fontsize=7.6, loc="lower left", frameon=True, facecolor="white", framealpha=0.92)
ax1.text(0.022, 2.8e-2, "Illustrative order-of-magnitude\nranges [EXP-ARCHIVE]",
         fontsize=6.9, color="#555555", style="italic")

# Panel (b): Normalized radar plot (illustrative 0–1 rubric; see Ch. 11 MCDA)
categories = ["Low Loss\n(1/tanδ)", "4 K Thermal\nCond. (κ)", "CTE Match\nto Si", "CMOS Fab\nReadiness", "Cost\nEfficiency"]
N = len(categories)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]

# Illustrative relative screening scores (0.1–1.0) — NOT experimental metrics!
radar_profiles = {
    "HR-Silicon (FZ)": ([0.90, 0.95, 1.00, 1.00, 0.85], "#2ca02c", "-"),
    "Sapphire":        ([0.95, 0.85, 0.80, 0.45, 0.60], "#1f77b4", "--"),
    "Fused Silica":    ([0.55, 0.25, 0.92, 0.55, 0.70], "#ff7f0e", "-."),
    "FR-4 PCB":        ([0.10, 0.15, 0.20, 0.30, 1.00], "#d62728", ":"),
}

ax2 = fig.add_subplot(1, 2, 2, polar=True)
ax2.set_theta_offset(np.pi / 2)
ax2.set_theta_direction(-1)
ax2.set_xticks(angles[:-1])
ax2.set_xticklabels(categories, fontsize=7.9, fontweight="bold")
ax2.tick_params(axis="x", pad=10)
ax2.set_ylim(0, 1.08)
ax2.set_yticks([0.25, 0.50, 0.75, 1.0])
ax2.set_yticklabels(["0.25", "0.50", "0.75", "1.0"], fontsize=6.6, color="#666666")
ax2.grid(color="#94a3b8", linestyle="--", alpha=0.45)

for label, (vals_r, col, ls) in radar_profiles.items():
    vr = vals_r + vals_r[:1]
    ax2.plot(angles, vr, color=col, lw=1.9, ls=ls, label=label)
    ax2.fill(angles, vr, color=col, alpha=0.08)

ax2.set_title("(b) Illustrative Multi-Objective Profile\n(Normalized 0–1; full MCDA in Ch. 11)", pad=18, fontsize=10.0, fontweight="bold")
ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.8, frameon=True, facecolor="white")

plt.tight_layout(w_pad=3.2)
fig3_path = FIG_DIR / "fig6_3_ashby_pareto_selection.png"
fig.savefig(fig3_path)
plt.close(fig)

print("\nSaved figures:")
for p in (fig1_path, fig2_path, fig3_path):
    print(f"  {p}")
