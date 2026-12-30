"""
Chapter 8 — Superconducting Qubits
Volume I, Part II | Q-MAT: Engineering Affordable Quantum Computers

What this script does:
  1. Numerically diagonalizes the exact Cooper-pair-box / transmon Hamiltonian
     H = 4 E_C (n - n_g)^2 - E_J cos(phi) in the truncated charge basis
     n in [-N, N] for E_J/E_C in {1, 10, 50} to show exponential suppression
     of charge dispersion alongside gentle anharmonicity alpha ~ -E_C/h.
  2. Sizes a target 5.0 GHz transmon (E_J/E_C = 50): C_Sigma, I_c, E_J, E_C,
     anharmonicity, and dispersive shift chi in circuit QED (cQED).
  3. Computes thermal photon population n_th(T) for a 5 GHz mode across 10 mK–4 K
     and models a hanger-coupled CPW readout resonator |S21(f)| (notch response).
  4. Exports three publication-quality PNG figures to ../content/figures/.

Installation:
  pip install numpy matplotlib
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FIG_DIR = Path(__file__).resolve().parent / "outputs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 10.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
})

# Exact SI constants
E_CHG = 1.602176634e-19
H = 6.62607015e-34
HBAR = H / (2.0 * np.pi)
KB = 1.380649e-23
PHI_0 = H / (2.0 * E_CHG)  # 2.067833848e-15 Wb

# ==============================================================================
# 1. EXACT CHARGE-BASIS TRANSMON DIAGONALIZATION
# ==============================================================================
def solve_cpb_levels(EJ_over_EC, ng_vals, N_cut=20):
    """Return energies E_0, E_1, E_2 in units of E_C across offset charge ng."""
    n = np.arange(-N_cut, N_cut + 1, dtype=float)
    dim = len(n)
    # -E_J cos(phi) = -(E_J/2) * sum(|n><n+1| + |n+1><n|)
    off = -0.5 * EJ_over_EC * np.ones(dim - 1)
    H_jos = np.diag(off, 1) + np.diag(off, -1)
    evals = np.zeros((len(ng_vals), 3))
    for i, ng in enumerate(ng_vals):
        H_ch = np.diag(4.0 * (n - ng)**2)
        e = np.linalg.eigvalsh(H_ch + H_jos)
        evals[i] = e[:3]
    return evals

ng_grid = np.linspace(-1.0, 1.0, 201)
ev_1  = solve_cpb_levels(1.0,  ng_grid)
ev_10 = solve_cpb_levels(10.0, ng_grid)
ev_50 = solve_cpb_levels(50.0, ng_grid)

print("=== 1. Charge Dispersion Suppression (Exact Charge Basis) ===")
for ratio, ev in [(1, ev_1), (10, ev_10), (50, ev_50)]:
    e01 = ev[:, 1] - ev[:, 0]
    e12 = ev[:, 2] - ev[:, 1]
    disp = e01.max() - e01.min()
    alpha_rel = (e12.mean() - e01.mean()) / e01.mean()
    # Normalized dispersion / E_01
    print(f"  E_J/E_C = {ratio:2d}: E_01/E_C = {e01.mean():.3f}, "
          f"charge dispersion dE_01/E_C = {disp:.4e}, alpha/E_01 = {alpha_rel:+.3f}")

# ==============================================================================
# 2. DESIGNING A 5.0 GHz TRANSMON (E_J / E_C = 50) + cQED DISPERSIVE SHIFT
# ==============================================================================
f01_target = 5.0e9  # Hz
ratio = 50.0
# f01 ≈ (sqrt(8 * ratio) - 1) * (E_C / h)  -> solve for E_C/h
f_EC = f01_target / (np.sqrt(8.0 * ratio) - 1.0)
f_EJ = ratio * f_EC
E_C_J = H * f_EC
E_J_J = H * f_EJ
C_sigma = E_CHG**2 / (2.0 * E_C_J)      # F
I_c = (2.0 * np.pi / PHI_0) * E_J_J     # A
alpha_GHz = -f_EC / 1e9                 # approximate transmon anharmonicity

# Exact check via matrix diagonalization
e01_exact_GHz = (ev_50[100, 1] - ev_50[100, 0]) * f_EC / 1e9
alpha_exact_GHz = ((ev_50[100, 2] - ev_50[100, 1]) - (ev_50[100, 1] - ev_50[100, 0])) * f_EC / 1e9

# cQED readout resonator & dispersive shift chi = g^2 * alpha / (Delta * (Delta + alpha))
f_r = 6.5e9         # Hz (readout resonator)
g_MHz = 100.0       # MHz (coupling strength g/2pi)
Delta_GHz = (f01_target - f_r) / 1e9  # -1.5 GHz
chi_MHz = (g_MHz**2) * (alpha_GHz * 1e3) / ((Delta_GHz * 1e3) * ((Delta_GHz + alpha_GHz) * 1e3))

print("\n=== 2. 5.0 GHz Transmon Design (E_J/E_C = 50) ===")
print(f"  E_C/h = {f_EC/1e6:.1f} MHz, E_J/h = {f_EJ/1e9:.3f} GHz")
print(f"  Exact f_01 = {e01_exact_GHz:.3f} GHz, exact alpha = {alpha_exact_GHz*1e3:.1f} MHz (approx: {alpha_GHz*1e3:.1f} MHz)")
print(f"  Total capacitance C_Sigma = {C_sigma*1e15:.1f} fF, Critical current I_c = {I_c*1e9:.1f} nA")
print(f"  Dispersive shift (f_r=6.5 GHz, g/2pi=100 MHz): chi/2pi = {chi_MHz:.2f} MHz (2*chi = {2*chi_MHz:.2f} MHz)")

# ==============================================================================
# 3. THERMAL PHOTON POPULATION & CPW NOTCH RESONATOR |S21(f)|
# ==============================================================================
print("\n=== 3. Thermal Photon Population n_th for 5.0 GHz Mode ===")
for T_K in [0.010, 0.020, 0.050, 0.100, 0.300, 4.000]:
    n_th = 1.0 / (np.exp(H * f01_target / (KB * T_K)) - 1.0)
    print(f"  T = {T_K*1e3:6.0f} mK -> n_th = {n_th:.3e}")

# Hanger-coupled notch resonator: S21(f) = 1 - (Q_L / Q_c) / (1 + 2j Q_L (f-f_r)/f_r)
f_span = np.linspace(f_r - 2.6e6, f_r + 1.6e6, 500)
Q_c = 1.2e4
Q_i = 5.0e4
Q_L = 1.0 / (1.0 / Q_c + 1.0 / Q_i)
S21_0 = 1.0 - (Q_L / Q_c) / (1.0 + 2j * Q_L * (f_span - f_r) / f_r)
S21_1 = 1.0 - (Q_L / Q_c) / (1.0 + 2j * Q_L * (f_span - (f_r + 2.0 * chi_MHz * 1e6)) / f_r)
print(f"\n  CPW Notch Resonator: Q_c={Q_c:.0f}, Q_i={Q_i:.0f}, Q_L={Q_L:.0f}, |S21(f_r)|={abs(1-Q_L/Q_c):.3f}")

# ==============================================================================
# FIGURE 8.1 — Exact Charge Dispersion (E_J/E_C = 1, 10, 50)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.85), sharey=False)
titles = [
    "$E_J/E_C = 1$\n(Cooper-Pair Box)",
    "$E_J/E_C = 10$\n(Intermediate)",
    "$E_J/E_C = 50$\n(Transmon Regime!)",
]
for ax, ev, ttl in zip(axes, [ev_1, ev_10, ev_50], titles):
    e_base = ev[:, 0].min()
    ax.plot(ng_grid, ev[:, 0] - e_base, color="#1f77b4", lw=2.1, label="$|0\\rangle$")
    ax.plot(ng_grid, ev[:, 1] - e_base, color="#d62728", lw=2.1, ls="--", label="$|1\\rangle$")
    ax.plot(ng_grid, ev[:, 2] - e_base, color="#2ca02c", lw=2.1, ls="-.", label="$|2\\rangle$")
    ax.set_xlabel("Offset Charge $n_g$")
    ax.set_title(ttl)
    ax.set_xlim(-1.0, 1.0)
    ax.grid(True, linestyle="--", alpha=0.3)

axes[0].set_ylabel("Energy $(E_m - E_{0,\\min}) / E_C$")
axes[0].legend(fontsize=8.0, loc="upper center", ncol=3, frameon=True, facecolor="white")

plt.tight_layout(w_pad=1.8)
fig1_path = FIG_DIR / "fig8_1_transmon_charge_dispersion.png"
fig.savefig(fig1_path)
plt.close(fig)

# ==============================================================================
# FIGURE 8.2 — cQED Circuit Schematic & Dispersive |S21(f)| Readout Shift
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.9, 4.15))

# Panel (a): Clean cQED block schematic
ax1.set_xlim(0, 10)
ax1.set_ylim(0, 6.0)
ax1.axis("off")
ax1.set_title("(a) Circuit QED (cQED) Transmon Architecture")

# Feedline
ax1.plot([0.5, 9.5], [4.9, 4.9], color="#0f172a", lw=2.4)
ax1.text(0.5, 5.2, "RF IN", fontsize=7.8, fontweight="bold", color="#0f172a")
ax1.text(8.55, 5.2, "OUT → AMP", fontsize=7.8, fontweight="bold", color="#0f172a")

# Coupling cap + CPW resonator
ax1.add_patch(FancyBboxPatch((3.1, 3.0), 3.8, 1.35, boxstyle="round,pad=0.1", fc="#dbeafe", ec="#1d4ed8", lw=1.4))
ax1.text(5.0, 3.68, "CPW Readout Resonator\n$f_r = 6.5$ GHz ($\\lambda/4$ or $\\lambda/2$)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1e3a8a")
ax1.plot([5.0, 5.0], [4.45, 4.9], color="#1d4ed8", lw=1.6, ls="--")
ax1.text(5.2, 4.65, "$Q_c$", fontsize=7.8, color="#1d4ed8", fontweight="bold")

# Coupling g arrow
ax1.annotate("", xy=(5.0, 2.25), xytext=(5.0, 2.95), arrowprops=dict(arrowstyle="<->", color="#7c3aed", lw=1.8))
ax1.text(5.25, 2.60, "$g / 2\\pi = 100$ MHz", fontsize=7.8, color="#6d28d9", fontweight="bold")

# Transmon box (capacitance + Josephson junction)
ax1.add_patch(FancyBboxPatch((2.6, 0.75), 4.8, 1.45, boxstyle="round,pad=0.1", fc="#fef3c7", ec="#b45309", lw=1.4))
ax1.text(5.0, 1.72, "Transmon Qubit ($f_{01} = 5.0$ GHz)", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#92400e")
ax1.text(5.0, 1.18, "Shunt $C_\\Sigma \\approx 73.6$ fF   ||   JJ ($I_c \\approx 26.5$ nA, $\\times$)\nAnharmonicity $\\alpha/2\\pi \\approx -263$ MHz (approx.)",
         ha="center", va="center", fontsize=7.2, color="#78350f")

ax1.text(5.0, 0.30, "Microwave drive ($XY$) flips $|0\\rangle\\leftrightarrow|1\\rangle$; shift $2\\chi$ reads qubit state!",
         ha="center", fontsize=7.5, color="#475569", style="italic")

# Panel (b): Dispersive S21 notch shift
f_MHz = (f_span - f_r) / 1e6
ax2.plot(f_MHz, np.abs(S21_0), color="#1f77b4", lw=2.2, label="Qubit in $|0\\rangle$")
ax2.plot(f_MHz, np.abs(S21_1), color="#d62728", lw=2.2, ls="--", label="Qubit in $|1\\rangle$ (shifted by $2\\chi$)")
ax2.annotate("", xy=(2.0 * chi_MHz, 0.25), xytext=(0.0, 0.25),
             arrowprops=dict(arrowstyle="<->", color="#111827", lw=1.2))
ax2.text(chi_MHz, 0.17, f"$2\\chi/2\\pi$ =\n{2*chi_MHz:.2f} MHz", ha="center", fontsize=7.4, fontweight="bold", color="#111827")
ax2.set_xlabel("Frequency Detuning $f - f_r$ (MHz)")
ax2.set_ylabel("Transmission Magnitude $|S_{21}(f)|$")
ax2.set_title("(b) Dispersive Readout Resonator Shift")
ax2.set_xlim(-2.6, 1.6)
ax2.set_ylim(0.08, 1.05)
ax2.grid(True, linestyle="--", alpha=0.3)
ax2.legend(fontsize=7.9, loc="lower right", frameon=True, facecolor="white")

plt.tight_layout(w_pad=2.2)
fig2_path = FIG_DIR / "fig8_2_cqed_and_dispersive_readout.png"
fig.savefig(fig2_path)
plt.close(fig)

# ==============================================================================
# FIGURE 8.3 — Thermal Photons & Participation-Ratio Loss Budget
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.05))

T_arr = np.logspace(np.log10(0.010), np.log10(4.0), 300)
for fq_GHz, col, ls in [(3.0, "#ff7f0e", "--"), (5.0, "#1f77b4", "-"), (8.0, "#2ca02c", "-.")]:
    nth = 1.0 / (np.exp(H * fq_GHz * 1e9 / (KB * T_arr)) - 1.0)
    ax1.loglog(T_arr * 1e3, nth, color=col, lw=2.1, ls=ls, label=f"$f_q = {fq_GHz:.0f}$ GHz")

ax1.axhline(1e-3, color="#64748b", ls=":", lw=1.0)
ax1.text(140, 2.2e-3, "target $\\bar{n}_{\\mathrm{th}} < 10^{-3}$", fontsize=7.4, color="#475569", fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88))
ax1.axvline(15, color="#0ea5e9", ls="--", lw=1.0)
ax1.text(17.5, 1.2e-9, "MXC\n~15 mK", fontsize=7.2, color="#0369a1", fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
ax1.set_xlabel("Effective Mode Temperature $T$ (mK)")
ax1.set_ylabel("Thermal Population $\\bar{n}_{\\mathrm{th}}$")
ax1.set_title("(a) Why Transmons Require ~10–20 mK")
ax1.set_xlim(10, 4000)
ax1.set_ylim(1e-10, 40)
ax1.grid(True, which="both", linestyle="--", alpha=0.28)
ax1.legend(fontsize=7.8, loc="upper left", frameon=True, facecolor="white")

# Panel (b): Illustrative surface/interface participation-ratio loss budget (pie/bar)
# Illustrative engineering decomposition [HYP]/[EXP-ARCHIVE] showing why thin surface oxides dominate!
loss_labels = ["MS interface\n(metal–sub.)", "SA interface\n(sub.–air)", "MA interface\n(metal–air)", "Bulk\nsubstrate", "Purcell /\nradiation"]
loss_frac = [42, 26, 19, 8, 5]  # illustrative % sum = 100
bar_cols = ["#dc2626", "#ea580c", "#f59e0b", "#3b82f6", "#64748b"]
bars = ax2.bar(np.arange(len(loss_labels)), loss_frac, color=bar_cols, edgecolor="#1e293b", linewidth=0.7, width=0.62)
ax2.set_xticks(np.arange(len(loss_labels)))
ax2.set_xticklabels(loss_labels, fontsize=7.6)
ax2.set_ylabel("Illustrative Share of $1/Q_i$ (%)")
ax2.set_title("(b) Illustrative Loss Budget ($1/Q_i = \\sum_k p_k \\tan\\delta_k$)")
ax2.set_ylim(0, 52)
ax2.grid(axis="y", linestyle="--", alpha=0.3)
for b, v in zip(bars, loss_frac):
    ax2.text(b.get_x() + b.get_width()/2, v + 1.2, f"{v}%", ha="center", fontsize=8.0, fontweight="bold", color="#1e293b")
ax2.text(0.5, -0.22, "Illustrative breakdown showing interface dominance (exact weights are geometry/material-specific)",
         transform=ax2.transAxes, ha="center", fontsize=6.9, color="#555555", style="italic")

plt.tight_layout(w_pad=2.2)
fig3_path = FIG_DIR / "fig8_3_thermal_photons_and_loss.png"
fig.savefig(fig3_path)
plt.close(fig)

print("\nSaved figures:")
for p in (fig1_path, fig2_path, fig3_path):
    print(f"  {p}")
