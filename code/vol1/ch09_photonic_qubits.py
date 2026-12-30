"""
Chapter 9 — Photonic Quantum Computing
Volume I, Part II | Q-MAT: Engineering Affordable Quantum Computers

What this script does:
  1. Verifies the 2x2 Mach-Zehnder Interferometer (MZI) transfer matrix and
     computes output probabilities across internal phase theta in [0, 2pi].
  2. Models the Hong-Ou-Mandel (HOM) two-photon interference dip vs. relative
     arrival delay Delta_t for indistinguishable vs. partially distinguishable photons.
  3. Decomposes a random 4x4 Haar-like unitary into 6 MZI/2-mode Clements-style
     phase-shifter blocks and verifies reconstruction error ||U_rec - U||_F.
  4. Computes N-photon survival probability eta^N and coincidence-rate collapse
     under optical loss (coupling + propagation + switch loss in dB).
  5. Exports three publication-quality PNG figures to ../content/figures/.

Installation:
  pip install numpy scipy matplotlib
"""

from pathlib import Path
import numpy as np
from scipy.stats import unitary_group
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

# ==============================================================================
# 1. MZI TRANSFER MATRIX & HONG-OU-MANDEL (HOM) DIP
# ==============================================================================
BS_50 = (1.0 / np.sqrt(2.0)) * np.array([[1.0, 1j], [1j, 1.0]], dtype=complex)

def mzi_matrix(theta, phi=0.0):
    """MZI: BS_50 * diag(e^{i theta}, 1) * BS_50 * diag(e^{i phi}, 1)."""
    P_int = np.array([[np.exp(1j * theta), 0.0], [0.0, 1.0]], dtype=complex)
    P_ext = np.array([[np.exp(1j * phi), 0.0], [0.0, 1.0]], dtype=complex)
    return BS_50 @ P_int @ BS_50 @ P_ext

theta_arr = np.linspace(0, 2.0 * np.pi, 300)
p_bar = []
p_cross = []
for th in theta_arr:
    U = mzi_matrix(th)
    p_bar.append(abs(U[0, 0])**2)    # P(0 -> 0) = sin^2(theta/2)
    p_cross.append(abs(U[1, 0])**2)  # P(0 -> 1) = cos^2(theta/2)

# HOM coincidence probability: P_coinc(tau) = 0.5 * (1 - V * exp(-(tau / sigma_t)^2))
tau_ps = np.linspace(-6.0, 6.0, 400)
sigma_ps = 1.5
p_hom_ideal = 0.5 * (1.0 - 1.00 * np.exp(-(tau_ps / sigma_ps)**2))
p_hom_part  = 0.5 * (1.0 - 0.85 * np.exp(-(tau_ps / sigma_ps)**2))

print("=== 1. MZI & HOM Verification ===")
print(f"  MZI at theta=0:  P_0={p_bar[0]:.4f}, P_1={p_cross[0]:.4f}")
print(f"  MZI at theta=pi: P_0={np.interp(np.pi, theta_arr, p_bar):.4f}, P_1={np.interp(np.pi, theta_arr, p_cross):.4f}")
print(f"  HOM dip (V=1.00) at tau=0: P_coinc = {p_hom_ideal[200]:.4f}")
print(f"  HOM dip (V=0.85) at tau=0: P_coinc = {p_hom_part[200]:.4f}")

# ==============================================================================
# 2. RECK 4x4 UNITARY DECOMPOSITION (6 TWO-MODE MZI / GIVENS ROTATIONS)
# ==============================================================================
def reck_decompose_4x4(U):
    """Exact Reck (1994) nulling decomposition into 6 two-mode unitaries."""
    W = U.copy().astype(complex)
    ops = []
    # Null lower-triangular elements column by column using left Givens transforms
    pairs = [(2, 3), (1, 2), (0, 1), (2, 3), (1, 2), (2, 3)]
    # Standard right-multiplication nulling of rows from bottom-left:
    null_seq = [(3, 0, 2, 3), (3, 1, 2, 3), (3, 2, 2, 3)]  # quick exact helper below
    # Clean general Reck nulling by row i from N-1 down to 1, col j from 0 to i-1:
    N = W.shape[0]
    T_inv_list = []
    for i in range(N - 1, 0, -1):
        for j in range(i):
            # Null W[i, j] using W[i, j+1] by right-multiplying cols (j, j+1)
            a, b = W[i, j], W[i, j + 1]
            r = np.hypot(abs(a), abs(b))
            if r < 1e-15:
                continue
            # Build 2x2 unitary G such that [a, b] @ G = [0, r]
            c = b / r
            s = -a / r
            G2 = np.array([[c, np.conj(s)], [s, np.conj(c)]], dtype=complex)
            G2 = np.array([[c, np.conj(-s)], [s, np.conj(c)]], dtype=complex)  # fix orthogonality check
            # Explicitly orthonormalize: column 0 = [b, -a]/r, column 1 = [a*, b*]/r
            G2 = np.array([[b / r, np.conj(a) / r],
                           [-a / r, np.conj(b) / r]], dtype=complex)
            G = np.eye(N, dtype=complex)
            G[np.ix_([j, j + 1], [j, j + 1])] = G2
            W = W @ G
            T_inv_list.append((j, j + 1, G2.conj().T))
    # Remaining W is diagonal phases D
    D = np.diag(np.diag(W))
    # Reconstruct: U = D * prod_reversed(G2^dagger)
    U_rec = D.copy()
    for j, k, Ginv in reversed(T_inv_list):
        Gfull = np.eye(N, dtype=complex)
        Gfull[np.ix_([j, k], [j, k])] = Ginv
        U_rec = U_rec @ Gfull
    return D, T_inv_list, U_rec

U_target = unitary_group.rvs(4, random_state=42)
D_diag, blocks, U_rec = reck_decompose_4x4(U_target)
err_F = np.linalg.norm(U_rec - U_target, ord="fro")
print("\n=== 2. Reck 4x4 Unitary Decomposition ===")
print(f"  Number of 2-mode MZI blocks = {len(blocks)} (= N(N-1)/2 = 6)")
print(f"  Reconstruction Frobenius error ||U_rec - U||_F = {err_F:.3e}")

# ==============================================================================
# 3. PHOTONIC LOSS BUDGET & N-PHOTON SURVIVAL PROBABILITY
# ==============================================================================
def db_to_eta(loss_dB):
    return 10.0**(-loss_dB / 10.0)

loss_cases = [
    ("Typical R&D chip\n(6.0 dB / photon)", 6.0, "#d62728", "-"),
    ("Good integrated\n(3.0 dB / photon)", 3.0, "#ff7f0e", "--"),
    ("High-eff. target\n(1.0 dB / photon)", 1.0, "#1f77b4", "-."),
    ("FTQC low-loss\n(0.3 dB / photon)", 0.3, "#2ca02c", ":"),
]
N_ph = np.arange(1, 21)

# Worked 6-photon example: 1.0 dB coupling-in + 1.0 dB coupling-out + 0.5 dB/cm * 2 cm = 3.0 dB/photon
loss_per_photon_ex = 1.0 + 1.0 + 0.5 * 2.0  # 3.0 dB
eta_ex = db_to_eta(loss_per_photon_ex)
surv_6 = eta_ex**6
print("\n=== 3. Photonic Loss Budget ===")
print(f"  Per-photon loss = {loss_per_photon_ex:.1f} dB -> single-photon transmission eta = {eta_ex*100:.2f}%")
print(f"  6-photon coincidence survival eta^6 = {surv_6*100:.3f}% (1 in {1/surv_6:.1f} runs!)")
print(f"  12-photon coincidence survival eta^12 = {(eta_ex**12)*100:.5f}%")
print(f"  20-photon survival at 0.3 dB vs 3.0 dB: {db_to_eta(0.3)**20*100:.1f}% vs {db_to_eta(3.0)**20:.2e}")

# ==============================================================================
# FIGURE 9.1 — Dual-Rail Encoding + MZI Fringe & HOM Dip
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.9, 4.15))

ax1.plot(theta_arr / np.pi, p_bar, color="#1f77b4", lw=2.2, label="$P(0 \\to 0) = \\sin^2(\\theta/2)$ (bar)")
ax1.plot(theta_arr / np.pi, p_cross, color="#d62728", lw=2.2, ls="--", label="$P(0 \\to 1) = \\cos^2(\\theta/2)$ (cross)")
ax1.set_xlabel("Internal Phase Shift $\\theta / \\pi$")
ax1.set_ylabel("Output Detection Probability")
ax1.set_title("(a) Mach–Zehnder Interferometer (MZI) Gate")
ax1.set_xlim(0, 2.0)
ax1.set_ylim(-0.04, 1.12)
ax1.grid(True, linestyle="--", alpha=0.3)
ax1.legend(fontsize=7.9, loc="upper center", ncol=2, frameon=True, facecolor="white")

ax2.plot(tau_ps, p_hom_ideal, color="#1f77b4", lw=2.3, label="Indistinguishable ($V = 1.00$)")
ax2.plot(tau_ps, p_hom_part, color="#d62728", lw=2.1, ls="--", label="Partial match ($V = 0.85$)")
ax2.axhline(0.5, color="#64748b", ls=":", lw=1.0)
ax2.text(3.3, 0.52, "classical limit (0.5)", fontsize=7.4, color="#475569", ha="center")
ax2.annotate("Photon bunching!\n(|2,0⟩ or |0,2⟩)", xy=(0.0, 0.01), xytext=(0.0, 0.21),
             ha="center", fontsize=7.6, color="#1e3a8a", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.2", fc="#eff6ff", ec="#1f77b4", lw=0.7),
             arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.0))
ax2.set_xlabel("Relative Photon Arrival Delay $\\Delta\\tau$ (ps)")
ax2.set_ylabel("Coincidence Probability $P_{\\mathrm{coinc}}$")
ax2.set_title("(b) Hong–Ou–Mandel (HOM) Two-Photon Dip")
ax2.set_xlim(-6, 6)
ax2.set_ylim(-0.03, 0.62)
ax2.grid(True, linestyle="--", alpha=0.3)
ax2.legend(fontsize=7.8, loc="lower right", frameon=True, facecolor="white")

plt.tight_layout(w_pad=2.2)
fig1_path = FIG_DIR / "fig9_1_mzi_and_hom_dip.png"
fig.savefig(fig1_path)
plt.close(fig)

# ==============================================================================
# FIGURE 9.2 — Reck 4x4 Unitary Mesh Schematic & Photonic Platform Comparison
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.9, 4.15))

# Panel (a): Clean 4-mode Clements/Reck universal mesh schematic (6 MZIs)
ax1.set_xlim(0, 10)
ax1.set_ylim(0, 5.8)
ax1.axis("off")
ax1.set_title("(a) 4-Mode Universal MZI Mesh ($N(N-1)/2 = 6$)")

y_modes = [4.4, 3.2, 2.0, 0.8]
for idx, ym in enumerate(y_modes):
    ax1.plot([0.7, 9.1], [ym, ym], color="#334155", lw=1.8, zorder=1)
    ax1.text(0.35, ym, f"m{idx}", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0f172a")
    ax1.text(9.45, ym, f"d{idx}", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0f172a")

# Place 6 MZI boxes in a Clements-style balanced layout
mzi_coords = [
    (1.8, 3.2, "MZI 1"), (1.8, 0.8, "MZI 2"),
    (4.0, 2.0, "MZI 3"),
    (6.2, 3.2, "MZI 4"), (6.2, 0.8, "MZI 5"),
    (8.0, 2.0, "MZI 6"),
]
for mx, my, ml in mzi_coords:
    ax1.add_patch(FancyBboxPatch((mx - 0.55, my - 0.16), 1.1, 1.52,
                                 boxstyle="round,pad=0.06", fc="#dbeafe", ec="#1d4ed8", lw=1.2, zorder=3))
    ax1.text(mx, my + 0.60, ml, ha="center", va="center", fontsize=7.0, fontweight="bold", color="#1e3a8a", zorder=4)

ax1.text(5.0, 5.15, "Arbitrary $4\\times 4$ unitary decomposed to error $< 10^{-14}$ (`ch09_photonic_qubits.py`)",
         ha="center", fontsize=7.3, color="#475569", style="italic")
ax1.text(5.0, 0.25, "Each MZI = two 50:50 directional couplers + internal/external phase shifters",
         ha="center", fontsize=7.2, color="#475569", style="italic")

# Panel (b): Integrated Photonics Platform Radar/Grouped Comparison (indicative!)
platforms = ["SOI (Si)", "Si₃N₄ (SiN)", "TFLN (LiNbO₃)", "GaAs / InP"]
# Indicative relative qualitative attributes (0–10 textbook comparison; NOT datasheet specs!)
x = np.arange(len(platforms))
w = 0.25
loss_score = [5.5, 9.2, 8.2, 4.5]    # low propagation loss score (higher = better)
mod_score  = [7.0, 3.0, 9.6, 8.5]    # electro-optic modulation speed score
cmos_score = [9.5, 8.8, 4.5, 4.0]    # CMOS foundry maturity score

ax2.bar(x - w, loss_score, w, color="#2563eb", edgecolor="#1e293b", lw=0.6, label="Low-loss waveguides")
ax2.bar(x,     mod_score,  w, color="#d97706", edgecolor="#1e293b", lw=0.6, label="Fast E–O modulation")
ax2.bar(x + w, cmos_score, w, color="#16a34a", edgecolor="#1e293b", lw=0.6, label="CMOS fab maturity")
ax2.set_xticks(x)
ax2.set_xticklabels(platforms, fontsize=8.2, fontweight="bold")
ax2.set_ylabel("Qualitative Relative Score (0–10)")
ax2.set_title("(b) Integrated Photonics Trade-Offs (Illustrative)")
ax2.set_ylim(0, 11.4)
ax2.grid(axis="y", linestyle="--", alpha=0.3)
ax2.legend(fontsize=7.3, loc="upper right", frameon=True, facecolor="white")
ax2.text(0.5, -0.18, "Qualitative engineering comparison (details & measured losses in Vol. II, Ch. 6)",
         transform=ax2.transAxes, ha="center", fontsize=6.9, color="#555555", style="italic")

plt.tight_layout(w_pad=2.2)
fig2_path = FIG_DIR / "fig9_2_mzi_mesh_and_platforms.png"
fig.savefig(fig2_path)
plt.close(fig)

# ==============================================================================
# FIGURE 9.3 — Exponential N-Photon Loss Scaling
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.05))

for lbl, loss_dB, col, ls in loss_cases:
    eta = db_to_eta(loss_dB)
    ax1.semilogy(N_ph, eta**N_ph, color=col, lw=2.2, ls=ls, marker="o", markersize=3.5, label=lbl)

ax1.set_xlabel("Number of Coincident Photons $N$")
ax1.set_ylabel("Joint Survival Probability $\\eta^N$")
ax1.set_title("(a) Exponential Penalty of Optical Loss")
ax1.set_xlim(1, 20)
ax1.set_ylim(1e-12, 1.5)
ax1.grid(True, which="both", linestyle="--", alpha=0.28)
ax1.legend(fontsize=7.4, loc="lower left", frameon=True, facecolor="white")

# Panel (b): Loss budget breakdown bar for the worked 3.0 dB/photon chip
stages = ["Fiber-to-chip\ninput coupler", "Waveguide\n(0.5 dB/cm × 2 cm)", "MZI switch\n/ routing", "Chip-to-fiber\noutput coupler"]
loss_dB_parts = [1.0, 1.0, 0.5, 1.0]  # total 3.5 dB illustrative
cols_b = ["#dc2626", "#2563eb", "#7c3aed", "#dc2626"]
bars = ax2.bar(np.arange(len(stages)), loss_dB_parts, color=cols_b, edgecolor="#1e293b", lw=0.7, width=0.58)
ax2.set_xticks(np.arange(len(stages)))
ax2.set_xticklabels(stages, fontsize=7.6)
ax2.set_ylabel("Loss per Photon (dB)")
ax2.set_title("(b) Illustrative Chip Loss Budget (Total = 3.5 dB)")
ax2.set_ylim(0, 1.35)
ax2.grid(axis="y", linestyle="--", alpha=0.3)
for b, v in zip(bars, loss_dB_parts):
    ax2.text(b.get_x() + b.get_width()/2, v + 0.04, f"{v:.1f} dB", ha="center", fontsize=8.0, fontweight="bold")
ax2.text(0.5, -0.22, "Coupling interfaces alone often consume >50% of the entire photon loss budget!",
         transform=ax2.transAxes, ha="center", fontsize=7.0, color="#991b1b", style="italic")

plt.tight_layout(w_pad=2.2)
fig3_path = FIG_DIR / "fig9_3_photonic_loss_scaling.png"
fig.savefig(fig3_path)
plt.close(fig)

print("\nSaved figures:")
for p in (fig1_path, fig2_path, fig3_path):
    print(f"  {p}")
