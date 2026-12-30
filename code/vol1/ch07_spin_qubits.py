"""
Chapter 7 — Semiconductor Spin Qubits (Project P7 Core)
Volume I, Part II | Q-MAT: Engineering Affordable Quantum Computers

What this script does:
  1. Computes double-quantum-dot (DQD) electrostatic charging energies and
     builds a classic "honeycomb" charge stability diagram (N1, N2) using the
     exact capacitance-matrix model (van der Wiel et al. formalism).
  2. Solves the exact 2-site Hubbard/Heisenberg exchange coupling J(detuning)
     and compares it to the deep (1,1) Schrieffer-Wolff limit J = 4 t_c^2 / U.
  3. Simulates thermal Zeeman initialization fidelity at B_0 = 1 T across T.
  4. Simulates a two-spin CZ/SWAP exchange gate under 1/f-like quasistatic
     detuning noise (Monte Carlo ensemble fidelity check).
  5. Exports three publication-quality PNG figures to ../content/figures/.

Installation:
  pip install numpy scipy matplotlib
"""

from pathlib import Path
import numpy as np
from scipy.linalg import expm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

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
E_CHG = 1.602176634e-19     # C
H = 6.62607015e-34          # J·s
HBAR = H / (2.0 * np.pi)    # J·s
KB = 1.380649e-23           # J/K
MU_B = 9.2740100783e-24     # J/T
G_SI = 2.00                 # silicon electron effective g-factor (~2.0)

# ==============================================================================
# 1. DOUBLE QUANTUM DOT CAPACITANCE MATRIX -> HONEYCOMB STABILITY DIAGRAM
# ==============================================================================
C1 = 50.0e-18      # total capacitance dot 1 (50 aF)
C2 = 50.0e-18      # total capacitance dot 2 (50 aF)
Cm = 8.0e-18       # inter-dot mutual capacitance (8 aF)
Cg1 = 10.0e-18     # plunger gate 1 capacitance (10 aF) -> alpha1 = Cg1/C1 = 0.20
Cg2 = 10.0e-18     # plunger gate 2 capacitance (10 aF) -> alpha2 = Cg2/C2 = 0.20

denom = C1 * C2 - Cm**2
E_C1 = (E_CHG**2) * C2 / denom / E_CHG * 1e3      # meV
E_C2 = (E_CHG**2) * C1 / denom / E_CHG * 1e3      # meV
E_Cm = (E_CHG**2) * Cm / denom / E_CHG * 1e3      # meV
alpha_1 = Cg1 / C1
alpha_2 = Cg2 / C2

print("=== 1. Double-Quantum-Dot Charging Energies ===")
print(f"  E_C1 = {E_C1:.3f} meV, E_C2 = {E_C2:.3f} meV, E_Cm = {E_Cm:.3f} meV")
print(f"  Lever arms: alpha_1 = {alpha_1:.2f} eV/V, alpha_2 = {alpha_2:.2f} eV/V")

# Ground-state (N1, N2) minimization over gate voltages (Vg1, Vg2) in mV
vg1_mV = np.linspace(-5.0, 40.0, 260)
vg2_mV = np.linspace(-5.0, 40.0, 260)
VG1, VG2 = np.meshgrid(vg1_mV * 1e-3, vg2_mV * 1e-3)

# Dimensionless induced charges ng1 = Cg1*Vg1/e, ng2 = Cg2*Vg2/e
ng1 = Cg1 * VG1 / E_CHG
ng2 = Cg2 * VG2 / E_CHG

best_E = np.full_like(VG1, np.inf)
best_N1 = np.zeros_like(VG1, dtype=int)
best_N2 = np.zeros_like(VG1, dtype=int)
for n1 in range(4):
    for n2 in range(4):
        d1 = n1 - ng1
        d2 = n2 - ng2
        U_mat = 0.5 * E_C1 * d1**2 + 0.5 * E_C2 * d2**2 + E_Cm * d1 * d2
        mask = U_mat < best_E
        best_E[mask] = U_mat[mask]
        best_N1[mask] = n1
        best_N2[mask] = n2

# Charge-transition gradient magnitude (synthetic charge-sensor signal dI/dVg1)
sensor_sig = np.abs(np.gradient(best_N1 + 0.72 * best_N2, axis=1)) + np.abs(np.gradient(best_N1 + 0.72 * best_N2, axis=0))

# ==============================================================================
# 2. HUBBARD EXCHANGE J(detuning) VS. SCHRIEFFER-WOLFF 4 t_c^2 / U
# ==============================================================================
U_hub = 3.0e3       # on-site charging energy U = 3000 ueV (3.0 meV)
t_c = 25.0          # inter-dot tunnel coupling t_c = 25 ueV
eps_arr = np.linspace(-2000.0, 2800.0, 400)  # detuning eps (ueV)

# Exact 3-state Hubbard singlet energies in {(1,1)S, (0,2)S, (2,0)S} basis:
# H_S = [[0, sqrt(2)*t_c, sqrt(2)*t_c],
#        [sqrt(2)*t_c, U - eps, 0],
#        [sqrt(2)*t_c, 0, U + eps]]  (triplet T0 sits at E = 0)
J_exact_ueV = np.zeros_like(eps_arr)
for idx, ep in enumerate(eps_arr):
    H_s = np.array([
        [0.0, np.sqrt(2.0) * t_c, np.sqrt(2.0) * t_c],
        [np.sqrt(2.0) * t_c, U_hub - ep, 0.0],
        [np.sqrt(2.0) * t_c, 0.0, U_hub + ep],
    ])
    J_exact_ueV[idx] = -np.linalg.eigvalsh(H_s)[0]  # J = E_T0 - E_S_gnd > 0

# Full symmetric Schrieffer-Wolff formula (includes both virtual (0,2)S and (2,0)S):
J_SW_ueV = 2.0 * t_c**2 / (U_hub - eps_arr) + 2.0 * t_c**2 / (U_hub + eps_arr)
J_0 = 4.0 * t_c**2 / U_hub
f_J0_MHz = J_0 * 1e-6 * E_CHG / H / 1e6
J_sym_exact = float(np.interp(0.0, eps_arr, J_exact_ueV))

print("\n=== 2. Exchange Coupling Verification (U=3000 ueV, t_c=25 ueV) ===")
print(f"  Deep (1,1) Schrieffer-Wolff J(0) = 4*t_c^2/U = {J_0:.4f} ueV ({f_J0_MHz:.2f} MHz)")
print(f"  Exact 3-state symmetric J(0) (w/ (2,0)&(0,2)) = {J_sym_exact:.4f} ueV")
print(f"  Exact 3-state J at eps=+2000 ueV: {np.interp(2000.0, eps_arr, J_exact_ueV):.3f} ueV")
print(f"  Sweet-spot derivative dJ/deps at eps=0: {np.interp(0.0, eps_arr, np.gradient(J_exact_ueV, eps_arr)):+.6f}")

# ==============================================================================
# 3. ZEEMAN SPLITTING & THERMAL INITIALIZATION FIDELITY
# ==============================================================================
B0 = 1.0  # T
E_Z_ueV = G_SI * MU_B * B0 / E_CHG * 1e6
f_L_GHz = G_SI * MU_B * B0 / H / 1e9
print("\n=== 3. Zeeman Thermal Initialization (B_0 = 1.0 T, g* = 2.0) ===")
print(f"  E_Z = {E_Z_ueV:.2f} ueV, Larmor frequency f_L = {f_L_GHz:.2f} GHz")
for T_K in [0.050, 0.100, 0.300, 1.000, 1.500]:
    p_gnd = 1.0 / (1.0 + np.exp(-E_Z_ueV * 1e-6 * E_CHG / (KB * T_K)))
    print(f"  T = {T_K*1e3:6.0f} mK -> Thermal P(|down>) = {p_gnd*100:.2f}%")

# ==============================================================================
# 4. TWO-SPIN EXCHANGE GATE & 1/f QUASISTATIC NOISE CHECK
# ==============================================================================
# Build Heisenberg Hamiltonian H_ex / hbar = J(t) * (S1 . S2) in basis {|uu>,|ud>,|du>,|dd>}
sx = 0.5 * np.array([[0, 1], [1, 0]], dtype=complex)
sy = 0.5 * np.array([[0, -1j], [1j, 0]], dtype=complex)
sz = 0.5 * np.array([[1, 0], [0, -1]], dtype=complex)
I2 = np.eye(2, dtype=complex)
S1dotS2 = np.kron(sx, sx) + np.kron(sy, sy) + np.kron(sz, sz)

# Exact SWAP time for J_gate = 20 MHz * h: U = exp(-i * pi * S1.S2) = SWAP (up to global phase)
f_J_gate = 20.0e6  # Hz (20 MHz)
t_SWAP_ns = 1.0 / (2.0 * f_J_gate) * 1e9  # J * t_SWAP / hbar = pi => t = h/(2J) = 25 ns
t_arr_ns = np.linspace(0, 220, 440)

psi0 = np.array([0, 1, 0, 0], dtype=complex)  # |up, down>
p_ud_ideal = []
p_du_ideal = []
for t_ns in t_arr_ns:
    U = expm(-1j * (2.0 * np.pi * f_J_gate * t_ns * 1e-9) * S1dotS2)
    psi = U @ psi0
    p_ud_ideal.append(abs(psi[1])**2)
    p_du_ideal.append(abs(psi[2])**2)

# Monte Carlo quasistatic detuning noise sigma_eps (Gaussian proxy for 1/f low-freq drift)
rng = np.random.default_rng(7)
N_mc = 500
eps_op = 2400.0     # tilted regime (steep dJ/deps) vs eps_sym = 0 (sweet spot, dJ/deps = 0!)
sig_eps_ueV = 80.0  # illustrative strong quasistatic charge noise to clearly show decay
dJ_deps_tilted = np.gradient(J_exact_ueV, eps_arr)[np.argmin(np.abs(eps_arr - eps_op))]
J_op = np.interp(eps_op, eps_arr, J_exact_ueV)
frac_std_tilted = (dJ_deps_tilted * sig_eps_ueV) / J_op

# Compare pure SWAP evolution in tilted regime vs ideal (sweet-spot dJ/deps = 0)
p_du_noisy = np.zeros_like(t_arr_ns)
for df_frac in rng.normal(0.0, frac_std_tilted, size=N_mc):
    f_j = f_J_gate * (1.0 + df_frac)
    p_du_noisy += np.sin(np.pi * f_j * t_arr_ns * 1e-9)**2
p_du_noisy /= N_mc

# Sweet spot (second-order sensitivity: delta_J / J ~ (sigma_eps / U)^2)
frac_std_sweet = (sig_eps_ueV / U_hub)**2
print("\n=== 4. Two-Spin SWAP Gate & Quasistatic Charge-Noise Sensitivity ===")
print(f"  Ideal SWAP time at J/h = 20 MHz: t_SWAP = {t_SWAP_ns:.1f} ns")
print(f"  At eps=2400 ueV, sigma_eps=80 ueV: delta_J/J (1st order) = {frac_std_tilted*100:.2f}%")
print(f"  At eps=0 sweet spot, delta_J/J (2nd order) ~ {frac_std_sweet*100:.4f}%")
print(f"  Noisy tilted P(|down,up>) at t_SWAP = {np.interp(t_SWAP_ns, t_arr_ns, p_du_noisy)*100:.2f}%")
print(f"  Noisy tilted P(|down,up>) at 5*t_SWAP (125 ns) = {np.interp(5*t_SWAP_ns, t_arr_ns, p_du_noisy)*100:.2f}%")

# ==============================================================================
# FIGURE 7.1 — Si-MOS vs Si/SiGe Stack Schematic & Double-Dot Stability Diagram
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.9, 4.45))

# Panel (a): Clean cross-section comparison (Si-MOS vs Si/SiGe)
ax1.set_xlim(0, 10)
ax1.set_ylim(0, 6.4)
ax1.axis("off")
ax1.set_title("(a) Candidate Spin-Qubit Material Stacks")

# Left column: Si-MOS
x0, w = 0.45, 4.2
ax1.add_patch(FancyBboxPatch((x0, 0.9), w, 2.2, boxstyle="square,pad=0", fc="#cbd5e1", ec="#334155", lw=0.9))
ax1.text(x0 + w/2, 1.55, "Purified $^{28}$Si substrate\n(natural Si or epi)", ha="center", va="center", fontsize=7.6, color="#1e293b")
ax1.add_patch(FancyBboxPatch((x0, 3.1), w, 0.55, boxstyle="square,pad=0", fc="#fde68a", ec="#b45309", lw=0.9))
ax1.text(x0 + w/2, 3.37, "Thermal SiO₂ (~5–10 nm)", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#78350f")
# Gates
for gx, gl, gc in [(x0+0.4, "B1", "#64748b"), (x0+1.1, "P1", "#2563eb"), (x0+1.8, "J", "#dc2626"), (x0+2.5, "P2", "#2563eb"), (x0+3.2, "B2", "#64748b")]:
    ax1.add_patch(FancyBboxPatch((gx, 3.68), 0.55, 0.72, boxstyle="square,pad=0", fc=gc, ec="#111827", lw=0.7))
    ax1.text(gx + 0.275, 4.04, gl, ha="center", va="center", fontsize=7.0, fontweight="bold", color="white")
# Dots at oxide interface
for dx in [x0+1.37, x0+2.77]:
    ax1.scatter(dx, 2.86, s=210, color="#0ea5e9", edgecolor="#0c4a6e", lw=1.0, zorder=5)
    ax1.text(dx, 2.86, "e⁻", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white", zorder=6)
ax1.text(x0 + w/2, 4.82, "Si-MOS Stack", ha="center", fontsize=9.2, fontweight="bold", color="#1e3a8a")
ax1.text(x0 + w/2, 0.45, "+ Large $E_{VS}$, dense CMOS\n– Interface charge noise", ha="center", va="center", fontsize=7.3, color="#334155")

# Right column: Si/SiGe
x1 = 5.35
ax1.add_patch(FancyBboxPatch((x1, 0.9), w, 1.35, boxstyle="square,pad=0", fc="#a7f3d0", ec="#065f46", lw=0.9))
ax1.text(x1 + w/2, 1.48, "Si₀.₇Ge₀.₃ relaxed buffer", ha="center", va="center", fontsize=7.3, color="#064e3b")
ax1.add_patch(FancyBboxPatch((x1, 2.25), w, 0.56, boxstyle="square,pad=0", fc="#bae6fd", ec="#0369a1", lw=0.9))
ax1.text(x1 + w/2, 2.02, "↑ Strained $^{28}$Si QW (~8–10 nm)", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#0c4a6e",
         bbox=dict(boxstyle="round,pad=0.10", fc="#ecfdf5", ec="none", alpha=0.88))
ax1.add_patch(FancyBboxPatch((x1, 2.81), w, 0.60, boxstyle="square,pad=0", fc="#a7f3d0", ec="#065f46", lw=0.9))
ax1.text(x1 + w/2, 3.11, "Si₀.₇Ge₀.₃ spacer (~30–50 nm)", ha="center", va="center", fontsize=6.9, color="#064e3b")
ax1.add_patch(FancyBboxPatch((x1, 3.41), w, 0.24, boxstyle="square,pad=0", fc="#fef08a", ec="#a16207", lw=0.7))
for gx, gl, gc in [(x1+0.4, "B1", "#64748b"), (x1+1.1, "P1", "#2563eb"), (x1+1.8, "J", "#dc2626"), (x1+2.5, "P2", "#2563eb"), (x1+3.2, "B2", "#64748b")]:
    ax1.add_patch(FancyBboxPatch((gx, 3.68), 0.55, 0.72, boxstyle="square,pad=0", fc=gc, ec="#111827", lw=0.7))
    ax1.text(gx + 0.275, 4.04, gl, ha="center", va="center", fontsize=7.0, fontweight="bold", color="white")
for dx in [x1+1.37, x1+2.77]:
    ax1.scatter(dx, 2.53, s=165, color="#0284c7", edgecolor="#082f49", lw=0.9, zorder=5)
    ax1.text(dx, 2.53, "e⁻", ha="center", va="center", fontsize=7.0, fontweight="bold", color="white", zorder=6)
ax1.text(x1 + w/2, 4.82, "Si/SiGe Heterostructure", ha="center", fontsize=9.2, fontweight="bold", color="#065f46")
ax1.text(x1 + w/2, 0.45, "+ Buried low-noise QW\n– Lower/variable $E_{VS}$, Ge alloy", ha="center", va="center", fontsize=7.3, color="#334155")

ax1.text(5.0, 5.65, "Plunger gates (P1, P2) set dot energies; barrier gate (J) tunes exchange",
         ha="center", fontsize=7.6, color="#475569", style="italic")

# Panel (b): Double-dot honeycomb charge stability diagram
ax2.imshow(sensor_sig, origin="lower", extent=[vg1_mV[0], vg1_mV[-1], vg2_mV[0], vg2_mV[-1]],
           cmap="Blues", aspect="auto", vmin=0, vmax=1.2)
for n1 in range(3):
    for n2 in range(3):
        mask = (best_N1 == n1) & (best_N2 == n2)
        if np.any(mask):
            ys, xs = np.where(mask)
            cx = vg1_mV[int(np.mean(xs))]
            cy = vg2_mV[int(np.mean(ys))]
            ax2.text(cx, cy, f"({n1},{n2})", ha="center", va="center",
                     fontsize=8.2, fontweight="bold", color="#1e293b")
# Mark (1,1) <-> (0,2) PSB transition line
ax2.annotate("PSB readout\n(1,1)↔(0,2)", xy=(16.5, 22.8), xytext=(27.0, 32.5),
             fontsize=7.6, color="#b91c1c", fontweight="bold", ha="center",
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#b91c1c", lw=0.8),
             arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.0))
ax2.set_xlabel("Plunger Gate $V_{g1}$ (mV)")
ax2.set_ylabel("Plunger Gate $V_{g2}$ (mV)")
ax2.set_title("(b) Honeycomb Charge Stability Diagram (P7)")

plt.tight_layout(w_pad=2.2)
fig1_path = FIG_DIR / "fig7_1_spin_stacks_and_honeycomb.png"
fig.savefig(fig1_path)
plt.close(fig)

# ==============================================================================
# FIGURE 7.2 — Exchange Coupling J(eps) & Two-Spin SWAP Under Charge Noise
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.25))

ax1.semilogy(eps_arr, J_exact_ueV, color="#1f77b4", lw=2.3, label="Exact 3-state Hubbard $J(\\varepsilon)$")
mask_sw = np.abs(eps_arr) < 2550
ax1.semilogy(eps_arr[mask_sw], J_SW_ueV[mask_sw], color="#d62728", lw=1.7, ls="--",
             label=r"Schrieffer–Wolff $\dfrac{2t_c^2}{U-\varepsilon} + \dfrac{2t_c^2}{U+\varepsilon}$")
ax1.axvline(0, color="#16a34a", ls=":", lw=1.3)
ax1.text(0, 1.45, "Symmetry sweet spot\n($\\varepsilon = 0,\\ dJ/d\\varepsilon = 0$)", fontsize=7.4,
         color="#15803d", fontweight="bold", ha="center",
         bbox=dict(boxstyle="round,pad=0.18", fc="#f0fdf4", ec="#16a34a", lw=0.6))
ax1.scatter([eps_op], [J_op], s=60, color="#d62728", zorder=5)
ax1.annotate("Tilted regime\n(steep $dJ/d\\varepsilon$)", xy=(eps_op, J_op), xytext=(1500, 12.5),
             fontsize=7.4, color="#b91c1c", ha="center",
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#b91c1c", lw=0.7),
             arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=0.9))
ax1.set_xlabel("Inter-dot Detuning $\\varepsilon$ (µeV)")
ax1.set_ylabel("Exchange Coupling $J$ (µeV)")
ax1.set_title("(a) Symmetric Exchange ($U=3$ meV, $t_c=25$ µeV)")
ax1.set_xlim(-2700, 2700)
ax1.set_ylim(0.5, 40)
ax1.grid(True, which="both", linestyle="--", alpha=0.28)
ax1.legend(fontsize=7.4, loc="upper left", frameon=True, facecolor="white")

ax2.plot(t_arr_ns, p_du_ideal, color="#1f77b4", lw=1.9, label="Ideal / sweet-spot SWAP ($J/h=20$ MHz)")
ax2.plot(t_arr_ns, p_du_noisy, color="#d62728", lw=2.0, ls="--", label="Tilted w/ $\\sigma_\\varepsilon = 80$ µeV noise")
ax2.axvline(t_SWAP_ns, color="#334155", ls=":", lw=1.0)
ax2.text(t_SWAP_ns + 3.0, 1.04, f"$t_{{\\mathrm{{SWAP}}}}={t_SWAP_ns:.0f}$ ns", fontsize=7.3, color="#334155", fontweight="bold")
ax2.set_xlabel("Exchange Pulse Duration $t$ (ns)")
ax2.set_ylabel("Population $P(|\\downarrow\\uparrow\\rangle)$")
ax2.set_title("(b) Two-Spin Exchange Oscillations & Dephasing")
ax2.set_xlim(0, 220)
ax2.set_ylim(-0.02, 1.15)
ax2.grid(True, linestyle="--", alpha=0.3)
ax2.legend(fontsize=7.4, loc="lower right", frameon=True, facecolor="white", framealpha=0.94)

plt.tight_layout(w_pad=2.2)
fig2_path = FIG_DIR / "fig7_2_exchange_and_swap_noise.png"
fig.savefig(fig2_path)
plt.close(fig)

# ==============================================================================
# FIGURE 7.3 — Thermal Zeeman Init & Elzerman / PSB Readout Schematic
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.15))

T_grid = np.linspace(0.02, 2.0, 300)
for B_val, col, ls in [(0.5, "#ff7f0e", "--"), (1.0, "#1f77b4", "-"), (2.0, "#2ca02c", "-.")]:
    ez = G_SI * MU_B * B_val
    p_down = 1.0 / (1.0 + np.exp(-ez / (KB * T_grid)))
    ax1.plot(T_grid * 1e3, p_down * 100.0, color=col, lw=2.1, ls=ls, label=f"$B_0 = {B_val:.1f}$ T ($f_L = {G_SI*MU_B*B_val/H/1e9:.0f}$ GHz)")

ax1.axhline(99.0, color="#64748b", ls=":", lw=1.0)
ax1.text(1350, 96.2, "99% target", fontsize=7.6, color="#475569", fontweight="bold")
ax1.set_xlabel("Electron Temperature $T_e$ (mK)")
ax1.set_ylabel("Ground-State Probability $P(|\\downarrow\\rangle)$ (%)")
ax1.set_title("(a) Thermal Zeeman Initialization ($g^* = 2.0$)")
ax1.set_xlim(20, 2000)
ax1.set_ylim(55, 102)
ax1.grid(True, linestyle="--", alpha=0.3)
ax1.legend(fontsize=7.7, loc="lower left", frameon=True, facecolor="white")

# Panel (b): Elzerman energy-selective readout schematic
ax2.set_xlim(0, 10)
ax2.set_ylim(0, 6.0)
ax2.axis("off")
ax2.set_title("(b) Elzerman Spin-to-Charge Readout ($T \\ll E_Z/k_B$)")

# Reservoir Fermi sea on right
ax2.fill_between([6.0, 9.4], 0.8, 3.1, color="#cbd5e1", alpha=0.85, edgecolor="#334155", lw=0.9)
ax2.plot([6.0, 9.4], [3.1, 3.1], color="#0f172a", lw=2.0)
ax2.text(7.7, 1.9, "Electron\nreservoir", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1e293b")
ax2.text(8.85, 3.35, "$E_F$", fontsize=8.5, fontweight="bold", color="#0f172a")

# Dot barrier & well
bx = [1.2, 1.2, 4.5, 4.5, 5.2, 5.2, 6.0]
by = [5.1, 1.1, 1.1, 4.6, 4.6, 3.1, 3.1]
ax2.plot(bx, by, color="#1e293b", lw=2.0)

# Two Zeeman levels straddling E_F
ax2.plot([1.5, 4.2], [2.4, 2.4], color="#1f77b4", lw=2.5)
ax2.text(1.4, 2.1, "$|\\downarrow\\rangle$ (stays in dot)", fontsize=7.6, color="#1f77b4", fontweight="bold")
ax2.plot([1.5, 4.2], [3.85, 3.85], color="#d62728", lw=2.5)
ax2.text(1.4, 4.12, "$|\\uparrow\\rangle$ (above $E_F$!)", fontsize=7.6, color="#d62728", fontweight="bold")

# Tunnel-out & reload arrows
ax2.annotate("", xy=(6.5, 3.85), xytext=(4.25, 3.85), arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.6))
ax2.text(5.45, 4.90, "1. $|\\uparrow\\rangle$ tunnels\nout → blip!", ha="center", fontsize=7.2, color="#d62728", fontweight="bold")
ax2.annotate("", xy=(4.25, 2.4), xytext=(6.05, 2.4), arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.4, ls="--"))
ax2.text(5.35, 1.75, "2. $|\\downarrow\\rangle$\nreloads", ha="center", fontsize=7.1, color="#1f77b4")

ax2.annotate("", xy=(2.85, 3.85), xytext=(2.85, 2.4), arrowprops=dict(arrowstyle="<->", color="#334155", lw=1.1))
ax2.text(2.98, 3.12, "$E_Z$", fontsize=8.3, fontweight="bold", color="#334155")

ax2.text(5.0, 0.42, "Charge sensor (SET / RF-reflectometry) detects the temporary 1-electron hop!",
         ha="center", fontsize=7.6, color="#475569", style="italic")

plt.tight_layout(w_pad=2.2)
fig3_path = FIG_DIR / "fig7_3_zeeman_and_elzerman.png"
fig.savefig(fig3_path)
plt.close(fig)

print("\nSaved figures:")
for p in (fig1_path, fig2_path, fig3_path):
    print(f"  {p}")
