"""Volume IV, Ch. 8 — Future of Affordable Quantum Computing (Wright's Law & Iso-Cost)."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

FIG_DIR = Path(__file__).resolve().parent / "outputs"
NAVY, TEAL, AMBER, SLATE, GRID_COL = "#0B192C", "#0F4C5C", "#B45309", "#475569", "#CBD5E1"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.6, "axes.titlesize": 9.6,
                     "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False})

def save_rgb(fig, name: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p = FIG_DIR / name
    fig.savefig(p, dpi=300, facecolor="white", transparent=False, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    with Image.open(p) as im:
        im.convert("RGB").save(p, format="PNG", dpi=(300, 300), optimize=True)

if __name__ == "__main__":
    V = np.logspace(0, 4, 200)  # cumulative units produced
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0))
    fig.subplots_adjust(wspace=0.28)
    for lr, col, ls, lbl in [(0.90, SLATE, "--", "90% curve ($b=0.152$)"),
                             (0.80, TEAL, "-", "80% curve ($b=0.322$, Wright 1936)"),
                             (0.75, NAVY, "-.", "75% curve ($b=0.415$)")]:
        b = -np.log2(lr)
        ax1.loglog(V, V ** (-b), color=col, ls=ls, lw=2.1, label=lbl)
    ax1.set_xlabel("Cumulative production volume $V / V_1$")
    ax1.set_ylabel("Normalized unit cost $C(V) / C_1$ [HYP]")
    ax1.set_title("(a) Wright's-Law Learning Curves")
    ax1.grid(True, which="both", color=GRID_COL, ls="--", lw=0.5)
    ax1.legend(fontsize=7.1, loc="lower left")

    # Multiplicative cost-reduction decomposition bar (illustrative 100x scenario [HYP])
    stages = ["Baseline\n(1.0x)", "QEC\n(qLDPC\n5x)", "Yield\n(2x)", "Cryo/Ctrl\n(2.5x)", "Fab Scale\n(4x)", "Combined\n(100x)"]
    rel_vals = [1.0, 1/5, 1/10, 1/25, 1/100, 1/100]
    colors = [SLATE, TEAL, TEAL, AMBER, NAVY, NAVY]
    ax2.bar(range(len(stages)), rel_vals, color=colors, width=0.62)
    ax2.set_yscale("log")
    ax2.set_xticks(range(len(stages)))
    ax2.set_xticklabels(stages, fontsize=6.9)
    ax2.set_ylabel("Cumulative relative $C_{\\mathrm{log}}$ [HYP]")
    ax2.set_title("(b) Compounding 100x Cost Path [HYP]")
    ax2.set_ylim(0.004, 2.2)
    ax2.grid(True, axis="y", which="both", color=GRID_COL, ls="--", lw=0.5)
    for i, v in enumerate(rel_vals):
        ax2.text(i, v * 1.25, f"{v:.2f}x" if v >= 0.05 else f"{v:.2f}x", ha="center", va="bottom",
                 fontsize=6.9, color=NAVY, fontweight="bold")

    save_rgb(fig, "fig8_1_wright_law_and_isocost.png")
    print(f"80% curve at V=1000: C/C1={1000**(-(-np.log2(0.80))):.4f} | 5*2*2.5*4 = {5*2*2.5*4}x")
