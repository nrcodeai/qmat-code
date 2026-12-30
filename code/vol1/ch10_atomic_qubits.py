"""
Chapter 10 — Neutral-Atom and Trapped-Ion Quantum Computing
Volume I, Part II | Q-MAT: Engineering Affordable Quantum Computers

What this script does:
  1. Computes the exact lowest stability boundary of the Mathieu equation
     (Paul trap parameters a, q) via Floquet monodromy matrix eigenvalues!
  2. Calculates Doppler cooling limit T_D, Lamb-Dicke parameter eta for
     171Yb+ / 40Ca+, and UHV background-gas collision lifetime scaling.
  3. Simulates exact two-atom Rydberg blockade Hamiltonian evolving |gg> under
     symmetric laser drive Omega across inter-atomic spacing r/R_b in [0.3, 3.0],
     showing the sqrt(2)*Omega collective Rabi enhancement in the blockaded regime!
  4. Exports three publication-quality PNG figures to ../content/figures/.

Installation:
  pip install numpy scipy matplotlib
"""

from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
import matplotlib.pyplot as plt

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
H = 6.62607015e-34
HBAR = H / (2.0 * np.pi)
KB = 1.380649e-23
AMU = 1.66053906660e-27

# ==============================================================================
# 1. PAUL TRAP MATHIEU STABILITY DIAGRAM (EXACT FLOQUET MONODROMY MATRIX)
# ==============================================================================
# d^2 u / d xi^2 + (a - 2 q cos(2 xi)) u = 0, period T = pi
def mathieu_stable(a, q, n_steps=40):
    """Return True if Floquet trace |Tr(M)| <= 2 for period pi."""
    dxi = np.pi / n_steps
    # Symplectic midpoint / leapfrog (fast & accurate for stability check)
    M = np.eye(2)
    for k in range(n_steps):
        xi = (k + 0.5) * dxi
        f = -(a - 2.0 * q * np.cos(2.0 * xi))
        # Velocity-Verlet step matrix for [[u], [u']]
        step = np.array([
            [1.0 + 0.5 * f * dxi**2, dxi],
            [f * dxi + 0.25 * f**2 * dxi**3, 1.0 + 0.5 * f * dxi**2],
        ])
        # Better: exact matrix exp for piecewise-constant f over dxi!
        A = np.array([[0.0, 1.0], [f, 0.0]])
        M = expm(A * dxi) @ M
    return abs(np.trace(M)) <= 2.0

q_grid = np.linspace(0.0, 1.05, 85)
a_grid = np.linspace(-0.20, 0.65, 85)
stable_map = np.zeros((len(a_grid), len(q_grid)), dtype=int)
for i, av in enumerate(a_grid):
    for j, qv in enumerate(q_grid):
        # 2D quadrupole trap requires BOTH (a, q) AND (-a, -q) stable (r_x, r_y)
        if mathieu_stable(av, qv, n_steps=30) and mathieu_stable(-av, -qv, n_steps=30):
            stable_map[i, j] = 1

print("=== 1. Paul Trap Stability & Lamb-Dicke Check ===")
# Typical secular freq check for 171Yb+ (m = 171 u) and 40Ca+ (m = 40 u)
for name, mass_u, lam_nm, omega_MHz in [
    ("171Yb+ (355 nm Raman, 2*pi*2 MHz)", 171.0, 355.0, 2.0),
    ("40Ca+  (729 nm optical, 2*pi*2 MHz)", 40.0, 729.0, 2.0),
]:
    m = mass_u * AMU
    k = 2.0 * np.pi / (lam_nm * 1e-9)
    eta = k * np.sqrt(HBAR / (2.0 * m * (2.0 * np.pi * omega_MHz * 1e6)))
    print(f"  {name}: Lamb-Dicke eta = {eta:.4f} (<< 1: resolved sidebands!)")

# Doppler cooling limit T_D = hbar * Gamma / (2 * k_B)
for sp, gam_MHz in [("87Rb (D2, 6.07 MHz)", 6.067), ("171Yb+ (369.5 nm, 19.6 MHz)", 19.6)]:
    T_D_uK = HBAR * (2.0 * np.pi * gam_MHz * 1e6) / (2.0 * KB) * 1e6
    print(f"  Doppler limit {sp}: T_D = {T_D_uK:.1f} uK")

# ==============================================================================
# 2. TWO-ATOM RYDBERG BLOCKADE DYNAMICS (r / R_b)
# ==============================================================================
# Basis: {|gg>, |gr>, |rg>, |rr>}
# H / hbar = (Omega/2) * (sig_x^(1) + sig_x^(2)) + V(r) |rr><rr|
# V(r) / hbar = Omega * (R_b / r)^6   (since R_b = (C_6 / (hbar * Omega))^(1/6))
def rydberg_evolve(r_over_Rb, t_norm_arr):
    V = (1.0 / r_over_Rb)**6  # in units of Omega
    H_m = np.array([
        [0.0, 0.5, 0.5, 0.0],
        [0.5, 0.0, 0.0, 0.5],
        [0.5, 0.0, 0.0, 0.5],
        [0.0, 0.5, 0.5, V],
    ], dtype=complex)
    psi0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
    p_rr = np.zeros_like(t_norm_arr)
    p_single = np.zeros_like(t_norm_arr)
    evals, evecs = np.linalg.eigh(H_m)
    coeffs = evecs.conj().T @ psi0
    for idx, t in enumerate(t_norm_arr):
        psi = evecs @ (coeffs * np.exp(-1j * evals * t))
        p_rr[idx] = abs(psi[3])**2
        p_single[idx] = abs(psi[1])**2 + abs(psi[2])**2
    return p_single, p_rr

t_omega = np.linspace(0.0, 4.0 * np.pi, 350)  # dimensionless Omega * t
p1_blk, prr_blk = rydberg_evolve(0.50, t_omega)   # strongly blockaded (V = 64 Omega!)
p1_mid, prr_mid = rydberg_evolve(1.00, t_omega)   # crossover (V = 1 Omega)
p1_far, prr_far = rydberg_evolve(2.50, t_omega)   # non-interacting (V = 0.004 Omega)

# Illustrative blockade radius for typical C6 / h ~ 860 GHz*um^6 (order-of-mag Rb n~70) & Omega/2pi = 2 MHz
C6_h_GHz_um6 = 860.0
Omega_MHz = 2.0
Rb_um = (C6_h_GHz_um6 * 1e3 / Omega_MHz)**(1.0 / 6.0)
print("\n=== 2. Rydberg Blockade Verification ===")
print(f"  Illustrative C6/h = {C6_h_GHz_um6} GHz·um^6, Omega/2pi = {Omega_MHz} MHz -> R_b = {Rb_um:.2f} um")
print(f"  At r/R_b = 0.50 (V=64 Omega): max P(|rr>) = {prr_blk.max():.4f}, max P(single) = {p1_blk.max():.4f}")
print(f"  At r/R_b = 2.50 (non-int.):   max P(|rr>) = {prr_far.max():.4f}")
print(f"  Collective Rabi peak at Omega*t = pi/sqrt(2) = {np.pi/np.sqrt(2):.3f}: "
      f"P_single = {np.interp(np.pi/np.sqrt(2), t_omega, p1_blk):.4f}")

# ==============================================================================
# 3. UHV BACKGROUND-GAS COLLISION LIFETIME SCALING (ILLUSTRATIVE)
# ==============================================================================
# Simple ideal-gas kinetic estimate: tau ~ 1 / (n * sigma * v_rms), with n = P/(kB*T)
# Typical indicative room-T H2 background gas parameters (T=300 K, m=2 u, sigma ~ 2e-18 m^2)
P_mbar = np.logspace(-12, -8, 100)
P_Pa = P_mbar * 100.0
n_gas = P_Pa / (KB * 300.0)
v_bar_H2 = np.sqrt(8.0 * KB * 300.0 / (np.pi * 2.0 * AMU))  # mean speed ~1780 m/s
sigma_col = 2.0e-18  # m^2 illustrative total elastic/inelastic collision cross-section
tau_s = 1.0 / (n_gas * sigma_col * v_bar_H2)
print("\n=== 3. Illustrative UHV Single-Atom Lifetime (H2 background, T=300 K) ===")
for p_mb in [1e-9, 1e-10, 1e-11, 1e-12]:
    t_val = np.interp(p_mb, P_mbar, tau_s)
    print(f"  P = {p_mb:.0e} mbar -> tau_1atom ≈ {t_val:.1f} s (100-atom array: {t_val/100:.2f} s)")

# ==============================================================================
# FIGURE 10.1 — Paul Trap Mathieu Stability & Ion-Chain / Tweezer Concept
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.9, 4.15))

ax1.contourf(q_grid, a_grid, stable_map, levels=[-0.5, 0.5, 1.5], colors=["#f8fafc", "#93c5fd"], alpha=0.95)
ax1.contour(q_grid, a_grid, stable_map, levels=[0.5], colors=["#1e3a8a"], linewidths=1.5)
ax1.axhline(0, color="#64748b", lw=0.7, ls="--")
ax1.scatter([0.45], [0.02], s=75, color="#dc2626", zorder=5, label="Typical RF Paul-trap operating point")
ax1.text(0.47, 0.09, "Stable\ntrapping\nregion", fontsize=8.0, fontweight="bold", color="#1e3a8a", ha="center")
ax1.set_xlabel("RF Mathieu Parameter $q$")
ax1.set_ylabel("DC Mathieu Parameter $a$")
ax1.set_title("(a) Exact 2D Quadrupole Paul-Trap Stability")
ax1.set_xlim(0.0, 1.05)
ax1.set_ylim(-0.20, 0.65)
ax1.grid(True, linestyle="--", alpha=0.3)
ax1.legend(fontsize=7.6, loc="upper left", frameon=True, facecolor="white")

# Panel (b): Illustrative UHV lifetime scaling (1 atom vs 100 atoms vs 1000 atoms)
ax2.loglog(P_mbar, tau_s, color="#1f77b4", lw=2.2, label="1 trapped atom/ion")
ax2.loglog(P_mbar, tau_s / 100.0, color="#ff7f0e", lw=2.0, ls="--", label="100-atom array (no loss)")
ax2.loglog(P_mbar, tau_s / 1000.0, color="#d62728", lw=2.0, ls="-.", label="1,000-atom array (no loss)")
ax2.axvline(1e-11, color="#16a34a", ls=":", lw=1.3)
ax2.text(1.2e-11, 2e2, "UHV target\n($10^{-11}$ mbar)", fontsize=7.3, color="#15803d", fontweight="bold")
ax2.set_xlabel("Background Gas Pressure $P$ (mbar)")
ax2.set_ylabel("Mean Time Before Any Collision $\\tau$ (s)")
ax2.set_title("(b) Illustrative UHV Collision Lifetime Scaling")
ax2.set_xlim(1e-12, 1e-8)
ax2.set_ylim(1e-3, 1e3)
ax2.grid(True, which="both", linestyle="--", alpha=0.28)
ax2.legend(fontsize=7.5, loc="upper right", frameon=True, facecolor="white")

plt.tight_layout(w_pad=2.2)
fig1_path = FIG_DIR / "fig10_1_paul_trap_and_uhv.png"
fig.savefig(fig1_path)
plt.close(fig)

# ==============================================================================
# FIGURE 10.2 — Two-Atom Rydberg Blockade Dynamics
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.9, 4.1))

ax1.plot(t_omega / np.pi, p1_blk, color="#1f77b4", lw=2.2, label="Blockaded ($r/R_b=0.5$): $P_{\\mathrm{single}}$")
ax1.plot(t_omega / np.pi, prr_blk, color="#d62728", lw=2.2, ls="--", label="Blockaded ($r/R_b=0.5$): $P(|rr\\rangle)$")
ax1.axvline(1.0 / np.sqrt(2.0), color="#16a34a", ls=":", lw=1.2)
ax1.text(1.0 / np.sqrt(2.0) + 0.06, 0.14, "$\\pi / \\sqrt{2}$\n($\\sqrt{2}\\Omega$ speedup!)", fontsize=7.2, color="#15803d", fontweight="bold")
ax1.set_xlabel("Dimensionless Drive $\\Omega t / \\pi$")
ax1.set_ylabel("State Population")
ax1.set_title("(a) Rydberg Blockade Suppresses $|rr\\rangle$")
ax1.set_xlim(0, 4.0)
ax1.set_ylim(-0.03, 1.12)
ax1.grid(True, linestyle="--", alpha=0.3)
ax1.legend(fontsize=7.5, loc="upper right", frameon=True, facecolor="white")

# Panel (b): Peak doubly-excited population P(|rr>) vs r/R_b crossover
r_sweep = np.linspace(0.35, 2.5, 90)
max_prr = [rydberg_evolve(rv, t_omega)[1].max() for rv in r_sweep]
ax2.plot(r_sweep, max_prr, color="#7c3aed", lw=2.4)
ax2.axvline(1.0, color="#dc2626", ls="--", lw=1.2)
ax2.text(1.04, 0.62, "Blockade radius\n$r = R_b$", fontsize=7.6, color="#b91c1c", fontweight="bold")
ax2.axvspan(0.35, 1.0, color="#10b981", alpha=0.09)
ax2.text(0.67, 0.85, "Blockade\n(CZ gate!)", fontsize=7.5, color="#047857", fontweight="bold", ha="center")
ax2.set_xlabel("Inter-Atomic Separation $r / R_b$")
ax2.set_ylabel("Peak Doubly-Excited $\\max\\,P(|rr\\rangle)$")
ax2.set_title("(b) Van der Waals Crossover ($V = C_6/r^6$)")
ax2.set_xlim(0.35, 2.5)
ax2.set_ylim(-0.03, 1.08)
ax2.grid(True, linestyle="--", alpha=0.3)

plt.tight_layout(w_pad=2.2)
fig2_path = FIG_DIR / "fig10_2_rydberg_blockade.png"
fig.savefig(fig2_path)
plt.close(fig)

# ==============================================================================
# FIGURE 10.3 — Qualitative Ion vs Neutral-Atom Architecture Snapshot
# ==============================================================================
fig, ax = plt.subplots(figsize=(9.2, 3.6))
metrics = ["Intrinsic\nIdentity", "2Q Gate\nFidelity*", "Connectivity /\nReconfig.", "Gate Speed\n(vs. solid-state)", "Compact Optics /\nCost Potential*"]
ion_vals = [9.8, 9.6, 8.8, 3.0, 4.2]
neu_vals = [9.8, 8.8, 9.0, 3.6, 5.2]

x = np.arange(len(metrics))
w = 0.34
b1 = ax.bar(x - w/2, ion_vals, w, color="#1f77b4", edgecolor="#1e293b", lw=0.7, label="Trapped Ions (Paul trap + shuttling)")
b2 = ax.bar(x + w/2, neu_vals, w, color="#10b981", edgecolor="#1e293b", lw=0.7, label="Neutral Atoms (Tweezers + Rydberg)")
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=8.3, fontweight="bold")
ax.set_ylabel("Qualitative Relative Profile (0–10)")
ax.set_title("Qualitative Comparison: Trapped-Ion vs. Neutral-Atom Platforms (Full MCDA in Ch. 11)")
ax.set_ylim(0, 11.4)
ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.legend(fontsize=8.0, loc="upper right", frameon=True, facecolor="white")
ax.text(0.5, -0.22, "*Illustrative pedagogical overview only — NOT benchmark scores or commercial pricing! See Ch. 11 (P18) for auditable MCDA.",
        transform=ax.transAxes, ha="center", fontsize=7.0, color="#555555", style="italic")

plt.tight_layout()
fig3_path = FIG_DIR / "fig10_3_atomic_comparison.png"
fig.savefig(fig3_path)
plt.close(fig)

print("\nSaved figures:")
for p in (fig1_path, fig2_path, fig3_path):
    print(f"  {p}")
