"""
Chapter 11 — Comparative Quantum Hardware Architecture (Project P18)
Volume I, Part II | Q-MAT: Engineering Affordable Quantum Computers

AUDITABLE MULTI-CRITERIA DECISION ANALYSIS (MCDA) ARCHITECTURE SELECTOR:
  - Compares all 5 major qubit platforms across 11 syllabus axes:
      1. Semiconductor Spin (Si-MOS / Si/SiGe)
      2. Superconducting Transmon (Al / Ta / Nb)
      3. Integrated Photonic (SiN / SOI / TFLN + SNSPD)
      4. Trapped Ion (Paul trap / surface trap)
      5. Neutral Atom (Optical tweezers + Rydberg)
  - Implements:
      * Weighted Sum Model (WSM)
      * TOPSIS (Technique for Order of Preference by Similarity to Ideal Solution)
      * 2,000-sample Dirichlet/Gaussian Monte Carlo weight-sensitivity analysis
      * Pareto-frontier extraction across Cost-Efficiency vs. Quantum Performance
  - STRICT PROVENANCE POLICY:
      * Matrix values are EXPLICITLY TAGGED as illustrative 1–10 ordinal
        pedagogical screening scores ([HYP]/[COMP] synthesis) — NOT commercial
        vendor quotes or fabricated absolute dollar figures!
      * Weights in every scenario sum strictly to 1.00 (100%).
      * Outputs rank-probability histograms and tornado sensitivity charts.

Installation:
  pip install numpy matplotlib
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

FIG_DIR = Path(__file__).resolve().parent / "outputs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.1,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
})

# ==============================================================================
# 1. AUDITABLE 5 × 11 ORDINAL SCREENING MATRIX (1 = POOR, 10 = EXCELLENT)
#    All entries explicitly labeled [HYP]/[COMP] pedagogical baseline scores!
#    (Replace with institution-specific [EXP] / audited quote inputs before capex!)
# ==============================================================================
ARCHS = [
    "Spin (Si)",
    "Supercond.",
    "Photonic",
    "Trapped Ion",
    "Neutral Atom",
]

CRITERIA = [
    "CAPEX Efficiency",       # 0: lower initial lab/machine cost -> higher score
    "OPEX / Power Eff.",      # 1: lower ongoing cooling/laser/facility cost
    "Cooling Simplicity",     # 2: higher T_op -> simpler cryogenics
    "Material Availability",  # 3: earth abundance & supply resilience
    "Low Fab Complexity",     # 4: maturity/access of fab/MPW process
    "Control Simplicity",     # 5: maturity/cost of RF/DC/optical control
    "Readout Simplicity",     # 6: fast, high-fid, low-cost readout
    "System Reliability",     # 7: uptime, drift stability, thermal cycling
    "Physical Scalability",   # 8: density/wiring/modularity path to 10^5–10^6
    "Quantum Performance",    # 9: fidelity + coherence + gate-speed synthesis
    "Mass-Prod. Potential",   # 10: leverage of high-volume CMOS/semiconductor fabs
]

# Shape: (5 architectures, 11 criteria) — illustrative 1–10 ordinal screening scores
# Zero fabricated commercial quotes; relative literature-informed synthesis [COMP]/[HYP]
SCORE_MATRIX = np.array([
    # CAP  OPX  COO  MAT  FAB  CTR  RDO  REL  SCA  QPF  MPS
    [ 6.5, 7.0, 6.5, 7.5, 6.0, 5.5, 5.5, 6.5, 8.8, 7.8, 9.2],  # Spin (Si-MOS / Si/SiGe)
    [ 4.5, 4.5, 2.5, 7.0, 7.5, 7.0, 7.8, 7.0, 6.2, 8.5, 6.8],  # Superconducting Transmon
    [ 5.5, 6.0, 6.8, 8.0, 7.2, 5.8, 6.2, 7.5, 7.8, 6.2, 8.5],  # Photonic (w/ ~1-2 K SNSPD)
    [ 5.0, 5.5, 8.2, 8.5, 6.5, 5.0, 8.8, 7.2, 5.2, 9.2, 4.5],  # Trapped Ion
    [ 5.8, 6.2, 8.6, 8.8, 7.0, 5.2, 7.5, 6.8, 7.5, 8.2, 5.0],  # Neutral Atom
], dtype=float)

# ==============================================================================
# 2. SCENARIO WEIGHT PROFILES (MUST SUM STRICTLY TO 1.00!)
# ==============================================================================
SCENARIOS = {
    "A: Research Lab Testbed": np.array(
        # CAP  OPX  COO  MAT  FAB  CTR  RDO  REL  SCA  QPF  MPS
        [0.20, 0.12, 0.12, 0.06, 0.10, 0.10, 0.08, 0.08, 0.04, 0.07, 0.03]
    ),
    "B: Near-Term High-Fidelity": np.array(
        [0.05, 0.05, 0.04, 0.04, 0.05, 0.08, 0.10, 0.12, 0.08, 0.34, 0.05]
    ),
    "C: Million-Qubit FTQC": np.array(
        [0.07, 0.08, 0.07, 0.06, 0.06, 0.06, 0.06, 0.08, 0.20, 0.10, 0.16]
    ),
    "D: Quantum Network Node": np.array(
        [0.06, 0.08, 0.14, 0.08, 0.06, 0.08, 0.08, 0.10, 0.12, 0.12, 0.08]
    ),
}
for name, w in SCENARIOS.items():
    assert np.isclose(w.sum(), 1.0, atol=1e-9), f"{name} weights sum to {w.sum()}!"

# ==============================================================================
# 3. WEIGHTED SUM MODEL (WSM) & TOPSIS
# ==============================================================================
def score_wsm(matrix, weights):
    """Normalized [0, 1] linear weighted sum (matrix already 1–10 higher=better)."""
    norm_m = matrix / 10.0
    return norm_m @ weights

def score_topsis(matrix, weights):
    """Vector-normalized TOPSIS closeness coefficient C_i* in [0, 1]."""
    denom = np.linalg.norm(matrix, axis=0)
    R = matrix / denom
    V = R * weights
    ideal_best = V.max(axis=0)
    ideal_worst = V.min(axis=0)
    d_plus = np.linalg.norm(V - ideal_best, axis=1)
    d_minus = np.linalg.norm(V - ideal_worst, axis=1)
    return d_minus / (d_plus + d_minus + 1e-15)

print("=== 1. Deterministic MCDA Results (WSM & TOPSIS) ===")
wsm_results = {}
topsis_results = {}
for sname, w in SCENARIOS.items():
    ws = score_wsm(SCORE_MATRIX, w)
    tp = score_topsis(SCORE_MATRIX, w)
    wsm_results[sname] = ws
    topsis_results[sname] = tp
    win_wsm = ARCHS[int(np.argmax(ws))]
    win_tp = ARCHS[int(np.argmax(tp))]
    print(f"\n  [{sname}] (weights sum = {w.sum():.2f})")
    print(f"    WSM  leader: {win_wsm:12s} | TOPSIS leader: {win_tp:12s}")
    for i, a in enumerate(ARCHS):
        print(f"      {a:13s}: WSM={ws[i]:.3f}, TOPSIS={tp[i]:.3f}")

# ==============================================================================
# 4. MONTE CARLO WEIGHT-SENSITIVITY ANALYSIS (2,000 DRAWS, ±25% NOISE)
# ==============================================================================
rng = np.random.default_rng(2026)
N_MC = 2000
win_probs = {}
for sname, w_base in SCENARIOS.items():
    wins = np.zeros(len(ARCHS), dtype=int)
    for _ in range(N_MC):
        # Multiplicative perturbation + renormalize to sum = 1
        w_pert = w_base * np.clip(rng.normal(1.0, 0.25, size=len(w_base)), 0.1, 2.0)
        w_pert /= w_pert.sum()
        # Also add tiny score uncertainty (+/- 0.5 pt ordinal uncertainty)
        m_pert = np.clip(SCORE_MATRIX + rng.normal(0.0, 0.45, size=SCORE_MATRIX.shape), 1.0, 10.0)
        s = score_wsm(m_pert, w_pert)
        wins[int(np.argmax(s))] += 1
    win_probs[sname] = wins / N_MC * 100.0

print("\n=== 2. Monte Carlo Rank-1 Probability (%, N=2000; ±25% wt, ±0.45 score) ===")
for sname, probs in win_probs.items():
    txt = ", ".join(f"{a}:{p:.1f}%" for a, p in zip(ARCHS, probs))
    print(f"  {sname:27s} -> {txt}")

# ==============================================================================
# 5. PARETO FRONTIER: AFFORDABILITY / SCALABILITY VS. QUANTUM PERFORMANCE
# ==============================================================================
afford_scale = 0.5 * (SCORE_MATRIX[:, 0] + SCORE_MATRIX[:, 10])  # mean(CAPEX Eff, Mass-Prod)
q_perf = SCORE_MATRIX[:, 9]                                       # Quantum Performance
pareto_idx = []
for i in range(len(ARCHS)):
    dom = False
    for j in range(len(ARCHS)):
        if i != j and (afford_scale[j] >= afford_scale[i] and q_perf[j] >= q_perf[i]) and (
            afford_scale[j] > afford_scale[i] or q_perf[j] > q_perf[i]
        ):
            dom = True
            break
    if not dom:
        pareto_idx.append(i)
print("\n=== 3. Two-Axis Pareto Frontier (Affordability/Mass-Prod vs Quantum Perf) ===")
print("  Non-dominated:", [ARCHS[i] for i in pareto_idx])

# ==============================================================================
# FIGURE 11.1 — 5×11 Heatmap & WSM Scores Across 4 Scenarios
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.3, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

im = ax1.imshow(SCORE_MATRIX, cmap="YlGnBu", vmin=1, vmax=10, aspect="auto")
ax1.set_xticks(np.arange(len(CRITERIA)))
ax1.set_xticklabels([c.replace(" ", "\n") for c in CRITERIA], fontsize=6.6, rotation=32, ha="right")
ax1.set_yticks(np.arange(len(ARCHS)))
ax1.set_yticklabels(ARCHS, fontsize=8.4, fontweight="bold")
for i in range(len(ARCHS)):
    for j in range(len(CRITERIA)):
        val = SCORE_MATRIX[i, j]
        tcol = "white" if val >= 7.6 else "#0f172a"
        ax1.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=7.0, fontweight="bold", color=tcol)
ax1.set_title("(a) Auditable Ordinal Score Matrix (1–10; [HYP]/[COMP])")
cbar = plt.colorbar(im, ax=ax1, fraction=0.038, pad=0.03)
cbar.set_label("Relative Score", fontsize=8.0)

# Panel (b): Grouped WSM bars across all 4 scenarios
x = np.arange(len(SCENARIOS))
arch_cols = ["#1f77b4", "#d62728", "#ff7f0e", "#9467bd", "#2ca02c"]
bw = 0.155
s_short = ["A: Research\nLab", "B: High-\nFidelity", "C: Million-\nQubit FTQC", "D: Quantum\nNetwork"]
for idx, (a, col) in enumerate(zip(ARCHS, arch_cols)):
    vals = [wsm_results[sn][idx] for sn in SCENARIOS]
    ax2.bar(x + (idx - 2) * bw, vals, bw, color=col, edgecolor="#1e293b", lw=0.45, label=a)
ax2.set_xticks(x)
ax2.set_xticklabels(s_short, fontsize=7.8, fontweight="bold")
ax2.set_ylabel("Weighted Sum Score (0–1)")
ax2.set_title("(b) Scenario-Dependent Rankings (No Universal Winner!)")
ax2.set_ylim(0.45, 0.96)
ax2.grid(axis="y", linestyle="--", alpha=0.3)
ax2.legend(fontsize=7.1, loc="upper right", ncol=2, frameon=True, facecolor="white")

plt.tight_layout(w_pad=2.0)
fig1_path = FIG_DIR / "fig11_1_mcda_heatmap_and_scenarios.png"
fig.savefig(fig1_path)
plt.close(fig)

# ==============================================================================
# FIGURE 11.2 — Monte Carlo Rank-1 Stability & TOPSIS vs WSM Check
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.9, 4.2))

# Stacked horizontal bar chart of rank-1 probabilities
y_pos = np.arange(len(SCENARIOS))
left = np.zeros(len(SCENARIOS))
for idx, (a, col) in enumerate(zip(ARCHS, arch_cols)):
    widths = np.array([win_probs[sn][idx] for sn in SCENARIOS])
    ax1.barh(y_pos, widths, left=left, height=0.58, color=col, edgecolor="white", lw=0.8, label=a)
    for yi, l, wd in zip(y_pos, left, widths):
        if wd >= 11.0:
            ax1.text(l + wd/2, yi, f"{wd:.0f}%", ha="center", va="center", fontsize=7.3, fontweight="bold", color="white")
    left += widths
ax1.set_yticks(y_pos)
ax1.set_yticklabels(["A: Lab\nTestbed", "B: High-\nFidelity", "C: FTQC\nScale", "D: Network\nNode"], fontsize=8.0, fontweight="bold")
ax1.invert_yaxis()
ax1.set_xlabel("Probability of Ranking #1 (%, 2,000 Monte Carlo Draws)")
ax1.set_title("(a) Sensitivity Analysis (±25% Weight, ±0.45 Score)")
ax1.set_xlim(0, 100)
ax1.legend(fontsize=7.2, loc="lower center", bbox_to_anchor=(0.5, -0.29), ncol=3, frameon=True, facecolor="white")

# Panel (b): TOPSIS vs WSM comparison for Scenario C (Million-Qubit FTQC)
sc_c = "C: Million-Qubit FTQC"
x_a = np.arange(len(ARCHS))
ax2.bar(x_a - 0.18, wsm_results[sc_c], 0.34, color="#2563eb", edgecolor="#1e293b", lw=0.6, label="WSM (0–1)")
ax2.bar(x_a + 0.18, topsis_results[sc_c], 0.34, color="#0d9488", edgecolor="#1e293b", lw=0.6, label="TOPSIS Closeness $C_i^*$")
ax2.set_xticks(x_a)
ax2.set_xticklabels(ARCHS, fontsize=7.6, rotation=16, ha="right", fontweight="bold")
ax2.set_ylabel("Normalized Score")
ax2.set_title("(b) Method Cross-Check: Scenario C (FTQC)")
ax2.set_ylim(0, 1.05)
ax2.grid(axis="y", linestyle="--", alpha=0.3)
ax2.legend(fontsize=7.8, loc="upper right", frameon=True, facecolor="white")

plt.tight_layout(w_pad=2.2)
fig2_path = FIG_DIR / "fig11_2_mcda_sensitivity_topsis.png"
fig.savefig(fig2_path)
plt.close(fig)

# ==============================================================================
# FIGURE 11.3 — Two-Axis Pareto Frontier (Affordability/Mass-Prod vs Performance)
# ==============================================================================
fig, ax = plt.subplots(figsize=(8.6, 4.35))

p_pts = sorted([(afford_scale[i], q_perf[i], ARCHS[i]) for i in pareto_idx], key=lambda t: t[0])
ax.plot([p[0] for p in p_pts], [p[1] for p in p_pts], color="#111827", lw=2.0, ls="--", zorder=2,
        label="Pareto frontier (non-dominated)")

offsets = {
    "Spin (Si)":    (0.0, -0.32, "center"),
    "Supercond.":   (0.0,  0.26, "center"),
    "Photonic":     (0.0,  0.26, "center"),
    "Trapped Ion":  (0.20, 0.14, "left"),
    "Neutral Atom": (0.20, -0.22, "left"),
}
for i, (a, col) in enumerate(zip(ARCHS, arch_cols)):
    ax.scatter(afford_scale[i], q_perf[i], s=140, color=col, edgecolor="#111827", lw=1.0, zorder=4)
    dx, dy, ha = offsets[a]
    ax.text(afford_scale[i] + dx, q_perf[i] + dy, a, fontsize=8.5, fontweight="bold", ha=ha,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.82))

ax.set_xlabel("Mean Affordability & Mass-Production Score: (CAPEX Eff. + CMOS/Fab Scale) / 2")
ax.set_ylabel("Quantum Performance Score (Fidelity + Coherence + Speed)")
ax.set_title("Pareto Frontier: Qubit Cost-Scalability vs. Quantum Performance (Illustrative P18)")
ax.set_xlim(4.2, 8.6)
ax.set_ylim(5.6, 9.9)
ax.grid(True, linestyle="--", alpha=0.3)
ax.legend(fontsize=8.2, loc="lower left", frameon=True, facecolor="white")
ax.text(0.5, -0.17, "Illustrative [HYP]/[COMP] ordinal synthesis — NOT commercial quotes. Provisional 8-site spin demonstrator remains subject to Vol. IV, Ch. 1–2 economics!",
        transform=ax.transAxes, ha="center", fontsize=6.9, color="#555555", style="italic")

plt.tight_layout()
fig3_path = FIG_DIR / "fig11_3_architecture_pareto.png"
fig.savefig(fig3_path)
plt.close(fig)

print("\nSaved figures:")
for p in (fig1_path, fig2_path, fig3_path):
    print(f"  {p}")
