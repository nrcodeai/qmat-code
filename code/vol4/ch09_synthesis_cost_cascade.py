"""
Q-MAT Volume IV, Ch. 9 — Synthesis: Closing the Cost Gap in Quantum Hardware
Status: Executable Simulation

Accepts JSON parameter inputs with explicit provenance tags ([FACT]/[EXP]/[COMP]/[HYP]/[TBD]),
computes the end-to-end material-to-logical-qubit cost cascade (yield, wiring, cryo/control load,
QEC overhead, C_phys, C_func, C_log, discounted TCO), executes N=5000 Monte Carlo uncertainty
propagation, emits a standardized Q-MAT Benchmark Card JSON, runs self-verification assertions,
and generates three publication-grade opaque RGB 300 DPI PNG figures.

NOTE: All cost numbers use NORMALIZED DIMENSIONLESS UNITS (no fabricated vendor USD quotes!).
Replace normalized unit fields strictly with audited RFQ CSV/JSON values ([TBD]) before procurement.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "outputs"
OUT_JSON_PARAMS = HERE / "ch09_cascade_params.json"
OUT_BENCHMARK_CARD = HERE / "ch09_benchmark_card.json"

NAVY, TEAL, AMBER, SLATE, GRID_COL, RED_ACC = (
    "#0B192C", "#0F4C5C", "#B45309", "#475569", "#CBD5E1", "#991B1B"
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 9.4,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_rgb(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p = FIG_DIR / name
    fig.savefig(p, dpi=300, facecolor="white", transparent=False, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    with Image.open(p) as im:
        im.convert("RGB").save(p, format="PNG", dpi=(300, 300), optimize=True)
    return p


DEFAULT_PARAMS = {
    "card_id": "QMAT-BM-2026-SYNTH-001",
    "architecture": "Si/SiGe 2D Spin Array (Provisional Q-MAT Baseline)",
    "material_stack": "28Si QW / Si0.7Ge0.3 / ALD dielectric / Ti-Pd overlapping gates",
    "currency_unit": "Normalized Parametric Index (NPI; 1.0 = ref. single fabricated qubit site; commercial USD = [TBD])",
    "provenance": {
        "defect_density_cm2": {"value": 0.40, "unit": "cm^-2", "tag": "[HYP]", "note": "Representative cleanroom baseline"},
        "site_area_cm2": {"value": 0.015, "unit": "cm^2", "tag": "[HYP]", "note": "Effective critical area per qubit cell incl. routing"},
        "nb_cluster_alpha": {"value": 2.0, "unit": "dimensionless", "tag": "[FACT]", "note": "Seeded negative-binomial clustering"},
        "tune_up_yield": {"value": 0.90, "unit": "fraction", "tag": "[HYP]", "note": "Electrical/dot tune-up survival after fab"},
        "p_2q": {"value": 0.002, "unit": "error/gate", "tag": "[HYP]", "note": "Illustrative target 2Q gate error"},
        "p_th": {"value": 0.010, "unit": "error/gate", "tag": "[FACT]", "note": "Surface-code circuit-level threshold (order of mag.)"},
        "p_L_target": {"value": 1e-12, "unit": "logical err/cycle", "tag": "[HYP]", "note": "Deep fault-tolerant algorithm target"},
        "qldpc_compression": {"value": 1.0, "unit": "dimensionless", "tag": "[HYP]", "note": "1.0 = planar surface code; 5.0 = optimistic qLDPC"},
        "rent_k": {"value": 4.0, "unit": "lines/qubit", "tag": "[FACT]", "note": "Nominal DC/RF lines per unmuxed spin site"},
        "rent_p": {"value": 0.55, "unit": "dimensionless", "tag": "[HYP]", "note": "Near-crossbar multiplexed wiring exponent"},
        "t_op_K": {"value": 0.020, "unit": "K", "tag": "[EXP]", "note": "Standard DR mixing-chamber baseline"},
        "power_per_qubit_4K_mW": {"value": 1.2, "unit": "mW/qubit", "tag": "[COMP]", "note": "Multiplexed cryo-CMOS budget ceiling check"},
        "n_log_per_module": {"value": 10, "unit": "logical qubits", "tag": "[HYP]", "note": "Amortization denominator"},
        "c_phys_die_npi": {"value": 1.0, "unit": "NPI/phys. qubit", "tag": "[HYP]", "note": "Reference die+pkg unit cost (USD [TBD])"},
        "c_ctrl_line_npi": {"value": 2.5, "unit": "NPI/IO line", "tag": "[HYP]", "note": "Amortized coax/AWG/DAC share (USD [TBD])"},
        "c_shared_capex_npi": {"value": 600.0, "unit": "NPI/module", "tag": "[HYP]", "note": "Cryostat/facility/rack CAPEX (USD [TBD])"},
        "opex_frac_per_yr": {"value": 0.14, "unit": "yr^-1", "tag": "[HYP]", "note": "Annual maintenance/power/staff fraction of CAPEX"},
        "horizon_years": {"value": 7, "unit": "yr", "tag": "[FACT]", "note": "Equipment depreciation horizon"},
        "discount_rate": {"value": 0.08, "unit": "yr^-1", "tag": "[HYP]", "note": "Engineering economics discount rate"},
        "mtbf_days": {"value": 90.0, "unit": "d", "tag": "[HYP]", "note": "Mean time between failures"},
        "mttr_days": {"value": 7.0, "unit": "d", "tag": "[EXP]", "note": "Typical DR warm/repair/cool cycle"},
    },
}


def surface_code_distance(p_ratio: float, p_L_target: float = 1e-12) -> tuple[int, float]:
    if not (0.0 < p_ratio < 1.0):
        raise ValueError(f"p/p_th must lie strictly in (0, 1); got {p_ratio}")
    raw = np.log(p_L_target / 0.1) / np.log(p_ratio)
    d = int(np.ceil(2.0 * raw - 1.0))
    if d % 2 == 0:
        d += 1
    d = max(3, d)
    p_L_achieved = float(0.1 * (p_ratio ** ((d + 1) / 2.0)))
    return d, p_L_achieved


def evaluate_cascade(p: dict[str, float]) -> dict[str, float]:
    # 1. Negative-binomial die yield * tune-up yield
    y_fab = (1.0 + (p["defect_density_cm2"] * p["site_area_cm2"]) / p["nb_cluster_alpha"]) ** (
        -p["nb_cluster_alpha"]
    )
    y_q = float(np.clip(y_fab * p["tune_up_yield"], 1e-6, 1.0))

    # 2. QEC surface-code distance & physical qubits per logical qubit
    p_ratio = p["p_2q"] / p["p_th"]
    d, p_L_ach = surface_code_distance(p_ratio, p["p_L_target"])
    n_phys_per_log = (2.0 * d * d) / p["qldpc_compression"]
    n_phys_total = n_phys_per_log * p["n_log_per_module"]

    # 3. Rent-rule I/O lines & 4 K active power load
    n_io = p["rent_k"] * (n_phys_total ** p["rent_p"])
    q_4k_W = n_phys_total * p["power_per_qubit_4K_mW"] * 1e-3

    # 4. Unit physical -> functioning -> logical qubit cost (normalized NPI)
    c_phys = p["c_phys_die_npi"]
    c_func = c_phys / y_q
    c_ctrl_total = n_io * p["c_ctrl_line_npi"]
    capex = p["c_shared_capex_npi"] + c_ctrl_total + n_phys_total * c_func

    # 5. Discounted OPEX -> TCO & Availability-adjusted logical-qubit cost
    years = np.arange(1, int(round(p["horizon_years"])) + 1)
    pv_factor = float(np.sum((1.0 + p["discount_rate"]) ** (-years)))
    annual_opex = p["opex_frac_per_yr"] * capex
    tco = capex + annual_opex * pv_factor

    avail = p["mtbf_days"] / (p["mtbf_days"] + p["mttr_days"])
    c_log = (tco / p["n_log_per_module"]) / avail

    return {
        "y_fab": y_fab,
        "y_q": y_q,
        "p_ratio": p_ratio,
        "code_distance_d": float(d),
        "p_L_achieved": p_L_ach,
        "n_phys_per_log": n_phys_per_log,
        "n_phys_total": n_phys_total,
        "n_io_lines": n_io,
        "q_4k_W": q_4k_W,
        "c_phys": c_phys,
        "c_func": c_func,
        "capex_npi": capex,
        "annual_opex_npi": annual_opex,
        "tco_npi": tco,
        "availability": avail,
        "c_log_npi": c_log,
    }


def extract_numeric(params_doc: dict) -> dict[str, float]:
    return {k: float(v["value"]) for k, v in params_doc["provenance"].items()}


def run_validation_tests(base_res: dict[str, float], base_p: dict[str, float]) -> None:
    assert 0.0 < base_res["y_q"] <= 1.0, "Yield out of (0,1]"
    assert base_res["c_func"] >= base_res["c_phys"], "C_func must >= C_phys"
    assert base_res["tco_npi"] >= base_res["capex_npi"], "TCO must >= CAPEX"
    assert base_res["p_L_achieved"] <= base_p["p_L_target"] * 1.0001, "Code distance failed target p_L"
    # Monotonicity: halving gate error must strictly reduce C_log
    better_p = dict(base_p, p_2q=base_p["p_2q"] * 0.5)
    assert evaluate_cascade(better_p)["c_log_npi"] < base_res["c_log_npi"], "Monotonicity check failed"
    # Conservation: c_log * n_log * avail == tco
    assert abs(base_res["c_log_npi"] * base_p["n_log_per_module"] * base_res["availability"] - base_res["tco_npi"]) < 1e-6
    print("[PASS] All 6 self-verification assertions passed.")


def run_monte_carlo(base_p: dict[str, float], n_samples: int = 5000, seed: int = 42) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    c_logs = np.empty(n_samples)
    for i in range(n_samples):
        s = dict(base_p)
        s["p_2q"] = float(np.clip(rng.normal(base_p["p_2q"], 0.25 * base_p["p_2q"]), 0.0005, 0.006))
        s["tune_up_yield"] = float(np.clip(rng.normal(base_p["tune_up_yield"], 0.06), 0.55, 0.99))
        s["defect_density_cm2"] = float(np.clip(rng.normal(base_p["defect_density_cm2"], 0.15), 0.05, 1.5))
        s["c_phys_die_npi"] = float(np.clip(rng.normal(base_p["c_phys_die_npi"], 0.20), 0.4, 2.0))
        s["rent_p"] = float(np.clip(rng.uniform(0.50, 0.68), 0.50, 0.68))
        s["mtbf_days"] = float(np.clip(rng.normal(base_p["mtbf_days"], 25.0), 20.0, 200.0))
        c_logs[i] = evaluate_cascade(s)["c_log_npi"]
    return {
        "n_samples": n_samples,
        "p10": float(np.percentile(c_logs, 10)),
        "p50": float(np.percentile(c_logs, 50)),
        "p90": float(np.percentile(c_logs, 90)),
        "iqr": float(np.percentile(c_logs, 75) - np.percentile(c_logs, 25)),
    }


def make_figures(base_p: dict[str, float], base_res: dict[str, float]) -> None:
    # --- FIGURE 9.1: Integrated Pareto Synthesis + Normalized Cascade Waterfall ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.05))
    fig.subplots_adjust(wspace=0.28)

    # Panel (a): Normalized cumulative cost cascade contribution [COMP/HYP]
    n_phys_base = base_res["n_phys_per_log"]
    c_raw_die = n_phys_base * base_res["c_phys"]
    c_yield_pen = n_phys_base * (base_res["c_func"] - base_res["c_phys"])
    c_ctrl_share = (base_res["n_io_lines"] * base_p["c_ctrl_line_npi"]) / base_p["n_log_per_module"]
    c_cryo_share = base_p["c_shared_capex_npi"] / base_p["n_log_per_module"]
    c_opex_share = (base_res["tco_npi"] - base_res["capex_npi"]) / base_p["n_log_per_module"]
    c_avail_pen = base_res["c_log_npi"] - (base_res["tco_npi"] / base_p["n_log_per_module"])

    labels = ["Raw Die\n(QEC×C)", "Yield\nLoss", "Wiring/\nControl", "Shared\nCryo", "OPEX\n(PV 7 yr)", "MTTR\nPenalty", "Total\nC_log"]
    vals = [c_raw_die, c_yield_pen, c_ctrl_share, c_cryo_share, c_opex_share, c_avail_pen, base_res["c_log_npi"]]
    colors = [TEAL, AMBER, SLATE, SLATE, AMBER, RED_ACC, NAVY]
    ax1.bar(range(len(labels)), vals, color=colors, width=0.66)
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels(labels, fontsize=6.7)
    ax1.set_ylabel("Normalized Cost per Logical Qubit (NPI)")
    ax1.set_title("(a) End-to-End Cost Cascade Breakdown [COMP/HYP]")
    ax1.grid(True, axis="y", color=GRID_COL, ls="--", lw=0.5)
    for i, v in enumerate(vals):
        ax1.text(i, v + max(vals) * 0.02, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5, color=NAVY, fontweight="bold")

    # Panel (b): 10-Axis Integrated Pareto Synthesis (Scalability/Econ vs. Coherence/Fidelity [COMP/HYP])
    archs = [
        ("Spin (Si/SiGe)", 8.6, 6.9, TEAL, 260),
        ("Supercond. (Ta)", 6.4, 7.6, NAVY, 260),
        ("Photonic (SiN)", 7.9, 5.4, AMBER, 260),
        ("Trapped Ion", 4.1, 9.2, SLATE, 220),
        ("Neutral Atom", 6.2, 8.2, RED_ACC, 220),
    ]
    for name, x_s, y_s, col, sz in archs:
        ax2.scatter([x_s], [y_s], s=sz, color=col, edgecolors="white", lw=1.2, zorder=5)
        dx, dy = (0.12, -0.45) if "Spin" in name else (0.12, 0.18) if "Neutral" in name else (-0.1, 0.25)
        ha = "left" if dx > 0 else "center"
        ax2.text(x_s + dx, y_s + dy, name, fontsize=6.9, color=NAVY, fontweight="bold", ha=ha)
    # Approximate Pareto frontier line (non-dominated points: Trapped Ion -> Neutral Atom -> Spin)
    ax2.plot([4.1, 6.2, 8.6], [9.2, 8.2, 6.9], color=NAVY, ls="--", lw=1.2, alpha=0.7, label="Approx. Pareto front")
    ax2.set_xlim(3.2, 9.9)
    ax2.set_ylim(4.6, 10.0)
    ax2.set_xlabel("Composite Fab/Control/Economic Score (Axes 6–10)")
    ax2.set_ylabel("Composite Coherence/Fidelity Score (Axes 1–5)")
    ax2.set_title("(b) Integrated 10-Axis Pareto Synthesis [COMP/HYP]")
    ax2.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax2.legend(fontsize=7.0, loc="lower left")
    save_rgb(fig, "fig9_1_cost_cascade_and_pareto.png")

    # --- FIGURE 9.2: Tornado Sensitivity & Rank-Reversal Boundary ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    fig.subplots_adjust(wspace=0.34)

    b0 = base_res["c_log_npi"]
    sweeps = [
        ("2Q gate error p_2Q\n(0.001 vs. 0.004)", dict(base_p, p_2q=0.001), dict(base_p, p_2q=0.004)),
        ("qLDPC factor\n(5x vs. 1x)", dict(base_p, qldpc_compression=5.0), dict(base_p, qldpc_compression=1.0)),
        ("Phys. unit cost\n(0.5x vs. 1.5x)", dict(base_p, c_phys_die_npi=0.5), dict(base_p, c_phys_die_npi=1.5)),
        ("Tune-up yield\n(0.98 vs. 0.65)", dict(base_p, tune_up_yield=0.98), dict(base_p, tune_up_yield=0.65)),
        ("Rent exponent p\n(0.50 vs. 0.65)", dict(base_p, rent_p=0.50), dict(base_p, rent_p=0.65)),
    ]
    for i, (lbl, p_lo, p_hi) in enumerate(sweeps):
        r_lo = evaluate_cascade(p_lo)["c_log_npi"] / b0
        r_hi = evaluate_cascade(p_hi)["c_log_npi"] / b0
        ax1.barh(i, r_hi - 1.0, left=1.0, height=0.55, color=RED_ACC if r_hi > 1 else TEAL, alpha=0.9)
        ax1.barh(i, r_lo - 1.0, left=1.0, height=0.55, color=TEAL, alpha=0.9)
    ax1.axvline(1.0, color=NAVY, lw=1.2)
    ax1.set_yticks(range(len(sweeps)))
    ax1.set_yticklabels([s[0] for s in sweeps], fontsize=7.2)
    ax1.set_xlabel("Relative C_log multiplier vs. baseline [HYP]")
    ax1.set_title("(a) Cascade Tornado Sensitivity")
    ax1.grid(True, axis="x", color=GRID_COL, ls="--", lw=0.5)

    # Panel (b): Rank-reversal boundary (Stack A: Spin baseline vs Stack B: Low-err / higher-cost SC)
    p_ratios = np.linspace(0.08, 0.45, 80)
    cost_mults = np.linspace(1.0, 5.0, 80)
    PR, CM = np.meshgrid(p_ratios, cost_mults)
    # Stack A (Spin): higher error p_A = PR, lower unit cost C_A = 1.0
    # Stack B (SC comparator): 25% lower relative error (0.75 * PR), higher unit cost C_B = CM
    dA = 2.0 * (np.log(1e-12 / 0.1) / np.log(PR)) - 1.0
    dB = 2.0 * (np.log(1e-12 / 0.1) / np.log(0.75 * PR)) - 1.0
    diff = (dB ** 2 * CM) - (dA ** 2 * 1.0)  # >0 => Spin cheaper; <0 => Low-err Stack B cheaper
    cs = ax2.contourf(PR, CM, diff, levels=[-1e9, 0, 1e9], colors=[NAVY, TEAL], alpha=0.22)
    ax2.contour(PR, CM, diff, levels=[0], colors=[AMBER], linewidths=2.2)
    ax2.text(0.16, 4.1, "Stack A Cheaper\n(Lower C_phys wins)", fontsize=7.2, color=TEAL, fontweight="bold")
    ax2.text(0.28, 1.12, "Stack B Cheaper\n(Lower p_2Q wins)", fontsize=7.0, color=NAVY, fontweight="bold")
    ax2.set_xlabel("Stack A error ratio $p_A / p_{\\mathrm{th}}$")
    ax2.set_ylabel("Unit-cost ratio $C_{\\mathrm{phys},B} / C_{\\mathrm{phys},A}$")
    ax2.set_title("(b) Rank-Reversal Boundary [COMP/HYP]")
    ax2.grid(True, color=GRID_COL, ls="--", lw=0.5)
    save_rgb(fig, "fig9_2_tornado_and_rank_reversal.png")

    # --- FIGURE 9.3: End-to-End Cost Cascade Schematic + 4-Scenario Decision Tree ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2))
    fig.subplots_adjust(wspace=0.14)
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 7.2)
    ax1.axis("off")
    ax1.set_title("(a) End-to-End Cost Cascade [FACT/COMP]", pad=6)
    steps = [
        (0.5, 6.0, SLATE, "1. Material & Interface Defects (D_it, TLS, 29Si)"),
        (0.5, 5.0, TEAL,  "2. Coherence & Gate Error (T1, T2*, p_2Q)"),
        (0.5, 4.0, TEAL,  "3. QEC Code Overhead (d, N_phys/log, qLDPC)"),
        (0.5, 3.0, AMBER, "4. Die / Tune-Up Yield & Defect Density (Y_q)"),
        (0.5, 2.0, AMBER, "5. Wiring, Cryo & Control Load (N_IO, Q_4K)"),
        (0.5, 1.0, NAVY,  "6. CAPEX / OPEX / MTTR Availability (TCO)"),
        (0.5, 0.0, RED_ACC, "7. Cost per Logical Qubit (C_log, NPI / USD [TBD])"),
    ]
    for x, y, col, txt in steps:
        ax1.add_patch(FancyBboxPatch((x, y), 9.0, 0.70, boxstyle="round,pad=0.05", facecolor=col, edgecolor="white"))
        ax1.text(x + 4.5, y + 0.35, txt, ha="center", va="center", color="white", fontsize=6.5, fontweight="bold")
    for y in [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]:
        ax1.annotate("", xy=(5.0, y - 0.25), xytext=(5.0, y - 0.02),
                     arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2))

    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 7.2)
    ax2.axis("off")
    ax2.set_title("(b) 4-Scenario Decision Roadmap [QMAT]", pad=6)
    ax2.add_patch(FancyBboxPatch((2.0, 5.8), 6.0, 0.90, boxstyle="round,pad=0.06", facecolor=NAVY, edgecolor="white"))
    ax2.text(5.0, 6.25, "Primary Mission & Resource\nEnvelope (MCDA Weights)", ha="center", va="center",
             color="white", fontsize=6.8, fontweight="bold")
    scenarios = [
        (0.2, 3.6, 4.4, 1.55, TEAL,  "1. Univ. / Emerging Lab\nT0–T2 + MPW Test Die\nSi-MOS / SC / SiN Optics"),
        (5.4, 3.6, 4.4, 1.55, SLATE, "2. NISQ Sci. Simulator\nMid-scale 2D / Analog\nNeutral Atom / Ion / SC"),
        (0.2, 0.8, 4.4, 1.55, NAVY,  "3. FTQC Modular Node\nHigh Yield + Cryo-CMOS\nSi/SiGe or α-Ta + qLDPC"),
        (5.4, 0.8, 4.4, 1.55, AMBER, "4. Quantum Network Node\nLong-Distance Fiber\nPhotonic SiN / WBG Spin"),
    ]
    for x, y, w, h, col, txt in scenarios:
        ax2.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", facecolor=col, edgecolor="white"))
        ax2.text(x + w / 2, y + h / 2, txt, ha="center", va="center", color="white",
                 fontsize=6.5, fontweight="bold", linespacing=1.35)
    for tx, ty in [(2.4, 5.20), (7.6, 5.20)]:
        ax2.annotate("", xy=(tx, ty), xytext=(5.0, 5.74), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2))
    ax2.annotate("", xy=(2.4, 2.40), xytext=(2.4, 3.55), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0, ls="--"))
    ax2.annotate("", xy=(7.6, 2.40), xytext=(7.6, 3.55), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0, ls="--"))
    save_rgb(fig, "fig9_3_scenario_decision_tree.png")


if __name__ == "__main__":
    OUT_JSON_PARAMS.write_text(json.dumps(DEFAULT_PARAMS, indent=2), encoding="utf-8")
    loaded = json.loads(OUT_JSON_PARAMS.read_text(encoding="utf-8"))
    base_p = extract_numeric(loaded)
    base_res = evaluate_cascade(base_p)
    run_validation_tests(base_res, base_p)
    mc = run_monte_carlo(base_p, n_samples=5000, seed=42)

    # Also test qLDPC 5x scenario
    qldpc_res = evaluate_cascade(dict(base_p, qldpc_compression=5.0))
    hot_res = evaluate_cascade(dict(base_p, rent_p=0.50, p_2q=0.001))

    card = {
        "card_id": loaded["card_id"],
        "status": "Executable Simulation ([COMP]/[HYP] — no vendor USD quotes)",
        "architecture": loaded["architecture"],
        "material_stack": loaded["material_stack"],
        "inputs_with_provenance": loaded["provenance"],
        "deterministic_outputs": base_res,
        "monte_carlo_c_log_npi": mc,
        "comparative_scenarios": {
            "qldpc_5x_c_log_npi": qldpc_res["c_log_npi"],
            "low_err_crossbar_c_log_npi": hot_res["c_log_npi"],
        },
        "limitations": [
            "All currency values use normalized dimensionless NPI; commercial USD quotes are [TBD].",
            "Surface-code formula p_L ~ 0.1*(p/p_th)^((d+1)/2) is an asymptotic order-of-magnitude approximation.",
            "Thermal/cryo-CMOS power check omits detailed stage-by-stage conduction integrals (see Vol. III Ch. 3).",
        ],
    }
    OUT_BENCHMARK_CARD.write_text(json.dumps(card, indent=2), encoding="utf-8")
    make_figures(base_p, base_res)

    print(f"BASE: y_fab={base_res['y_fab']*100:.2f}%, y_q={base_res['y_q']*100:.2f}%, d={int(base_res['code_distance_d'])}, N_phys/log={base_res['n_phys_per_log']:.0f}")
    print(f"BASE: N_phys_total={base_res['n_phys_total']:.0f}, N_IO={base_res['n_io_lines']:.1f}, Q_4K={base_res['q_4k_W']:.2f} W")
    print(f"BASE: C_phys={base_res['c_phys']:.2f}, C_func={base_res['c_func']:.3f}, CAPEX={base_res['capex_npi']:.1f}, TCO={base_res['tco_npi']:.1f}, A={base_res['availability']*100:.2f}%, C_log={base_res['c_log_npi']:.1f} NPI")
    print(f"MC (N={mc['n_samples']}): P10={mc['p10']:.1f}, P50={mc['p50']:.1f}, P90={mc['p90']:.1f}, IQR={mc['iqr']:.1f} NPI")
    print(f"SCENARIO qLDPC 5x: C_log={qldpc_res['c_log_npi']:.1f} NPI ({base_res['c_log_npi']/qldpc_res['c_log_npi']:.2f}x reduction)")
    print(f"SCENARIO p_2Q=0.001 + crossbar p=0.50: C_log={hot_res['c_log_npi']:.1f} NPI ({base_res['c_log_npi']/hot_res['c_log_npi']:.2f}x reduction)")
