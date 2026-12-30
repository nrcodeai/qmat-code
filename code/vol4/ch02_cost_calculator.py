"""Volume IV, Ch. 2 — Quantum Hardware Economics (Project P14 Parametric Logical-Cost Model)."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

FIG_DIR = Path(__file__).resolve().parent / "outputs"
NAVY, TEAL, AMBER, SLATE, GRID_COL, RED_ACC = "#0B192C", "#0F4C5C", "#B45309", "#475569", "#CBD5E1", "#991B1B"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.6, "axes.titlesize": 9.6,
                     "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False})

def save_rgb(fig, name: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p = FIG_DIR / name
    fig.savefig(p, dpi=300, facecolor="white", transparent=False, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    with Image.open(p) as im:
        im.convert("RGB").save(p, format="PNG", dpi=(300, 300), optimize=True)

def surface_code_d(p_ratio: float, p_L_target: float = 1e-12) -> int:
    # Fowler-style scaling: p_L ~ 0.1 * (p / p_th)^((d+1)/2)
    val = np.log(p_L_target / 0.1) / np.log(p_ratio)
    d = int(np.ceil(2.0 * val - 1.0))
    if d % 2 == 0:
        d += 1
    return max(3, d)

def rel_c_log(p_ratio=0.5, y_q=0.80, c_phys=1.0, c_shared=200.0, n_log=10.0):
    d = surface_code_d(p_ratio)
    n_phys_per_log = 2 * d * d
    return (n_phys_per_log / y_q) * c_phys + (c_shared / n_log), d, n_phys_per_log

if __name__ == "__main__":
    ratios = np.linspace(0.05, 0.70, 50)
    n_phys_arr = np.array([2 * surface_code_d(r) ** 2 for r in ratios])
    # Normalized relative cost index (baseline: p/p_th=0.1, Y_q=0.8 -> 1.0)
    base_cost, d_base, n_base = rel_c_log(0.10, 0.80, 1.0, 200.0, 10.0)
    c_rel = np.array([rel_c_log(r, 0.80, 1.0, 200.0, 10.0)[0] / base_cost for r in ratios])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0))
    fig.subplots_adjust(wspace=0.30)

    ax1.semilogy(ratios, c_rel, color=NAVY, lw=2.2, label="Relative $C_{\\mathrm{log}}$ (norm. at 0.1)")
    ax1.axhline(1.0, color=TEAL, ls="--", lw=1.0, label="Baseline $p/p_{\\mathrm{th}} = 0.10$")
    ax1.set_xlabel("Error ratio $p / p_{\\mathrm{th}}$ (target $p_L = 10^{-12}$)")
    ax1.set_ylabel("Normalized cost per logical qubit [HYP]")
    ax1.set_title("(a) Surface-Code Logical-Cost Scaling")
    ax1.grid(True, which="both", color=GRID_COL, ls="--", lw=0.5)
    ax1.legend(fontsize=7.2)

    # Tornado sensitivity around baseline (p_ratio=0.25, Y_q=0.70, c_phys=1.0, c_shared=200, n_log=10)
    b0, d0, _ = rel_c_log(0.25, 0.70, 1.0, 200.0, 10.0)
    factors = [
        ("Error ratio $p/p_{\\mathrm{th}}$\n(0.10 vs. 0.45)", rel_c_log(0.10, 0.70, 1.0, 200.0, 10.0)[0]/b0, rel_c_log(0.45, 0.70, 1.0, 200.0, 10.0)[0]/b0),
        ("Qubit yield $Y_q$\n(0.95 vs. 0.40)", rel_c_log(0.25, 0.95, 1.0, 200.0, 10.0)[0]/b0, rel_c_log(0.25, 0.40, 1.0, 200.0, 10.0)[0]/b0),
        ("Phys. unit cost $C_{\\mathrm{phys}}$\n(0.5x vs. 1.5x)", rel_c_log(0.25, 0.70, 0.5, 200.0, 10.0)[0]/b0, rel_c_log(0.25, 0.70, 1.5, 200.0, 10.0)[0]/b0),
        ("Shared DR/ctrl $C_{\\mathrm{shared}}$\n(100 vs. 400 units)", rel_c_log(0.25, 0.70, 1.0, 100.0, 10.0)[0]/b0, rel_c_log(0.25, 0.70, 1.0, 400.0, 10.0)[0]/b0),
    ]
    ys = np.arange(len(factors))
    for i, (lbl, lo, hi) in enumerate(factors):
        ax2.barh(i, hi - 1.0, left=1.0, height=0.52, color=RED_ACC if hi > 1 else TEAL, alpha=0.9)
        ax2.barh(i, lo - 1.0, left=1.0, height=0.52, color=TEAL, alpha=0.9)
    ax2.axvline(1.0, color=NAVY, lw=1.2)
    ax2.set_yticks(ys)
    ax2.set_yticklabels([f[0] for f in factors], fontsize=7.6)
    ax2.set_xlabel("Relative $C_{\\mathrm{log}}$ multiplier vs. base [HYP]")
    ax2.set_title("(b) Tornado Sensitivity (Base $d=%d$)" % d0)
    ax2.grid(True, axis="x", color=GRID_COL, ls="--", lw=0.5)

    save_rgb(fig, "fig2_1_logical_cost_and_tornado.png")
    c05, d05, n05 = rel_c_log(0.50, 0.80, 1.0, 200.0, 10.0)
    c01, d01, n01 = rel_c_log(0.10, 0.80, 1.0, 200.0, 10.0)
    print(f"p/p_th=0.50: d={d05}, N_phys/log={n05} | p/p_th=0.10: d={d01}, N_phys/log={n01}")
    print(f"Logical cost multiplier (0.50 / 0.10) = {c05/c01:.2f}x")
