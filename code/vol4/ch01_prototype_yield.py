"""Volume IV, Ch. 1 — Multi-Qubit Prototype Development (Project P15 Yield & Staged Gates)."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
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

if __name__ == "__main__":
    y1 = np.linspace(0.70, 1.00, 200)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0))
    fig.subplots_adjust(wspace=0.25)

    for N, col, ls, lbl in [(2, SLATE, ":", "2-site die ($Y_1^2$)"),
                            (4, TEAL, "--", "4-site die ($Y_1^4$)"),
                            (8, NAVY, "-", "8-site Q-MAT ($Y_1^8$)"),
                            (16, RED_ACC, "-.", "16-site tile ($Y_1^{16}$)")]:
        ax1.plot(y1 * 100, (y1 ** N) * 100, color=col, ls=ls, lw=2.0, label=lbl)
    ax1.axhline(50, color=AMBER, ls="--", lw=1.1, label="50% die-yield gate")
    ax1.set_xlabel("Single-site functional yield $Y_1$ (%)")
    ax1.set_ylabel("Full-array die yield $Y_N = Y_1^N$ (%)")
    ax1.set_title("(a) Multiplicative Prototype Yield")
    ax1.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax1.legend(fontsize=7.2, loc="upper left")

    ax2.set_xlim(0, 10)
    ax2.set_ylim(0.2, 6.2)
    ax2.axis("off")
    ax2.set_title("(b) Staged De-Risking Roadmap [QMAT]", pad=6)
    gates = [
        (0.4, 0.5, 9.2, 0.90, SLATE, "GATE 0  |  Material Coupons\nWitness CPW, Hall bar, breakdown cap, XPS/XRD"),
        (0.4, 1.6, 9.2, 0.90, TEAL,  "GATE 1  |  1-Qubit Core\nRabi, Ramsey T2*, T1, single-shot readout"),
        (0.4, 2.7, 9.2, 0.90, TEAL,  "GATE 2  |  2-Qubit Coupler\nExchange/CZ tune-up, residual ZZ, 2Q RB"),
        (0.4, 3.8, 9.2, 0.90, AMBER, "GATE 3  |  4-Qubit Tile\nFDM readout, virtual gates, crosstalk cancel"),
        (0.4, 4.9, 9.2, 0.90, NAVY,  "GATE 4  |  8-Site Demonstrator (P15)\nFull stack, cryo budget, TCO model validation"),
    ]
    for x, y, w, h, col, txt in gates:
        ax2.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", facecolor=col, edgecolor="white"))
        ax2.text(x + w / 2, y + h / 2, txt, ha="center", va="center", color="white",
                 fontsize=6.9, fontweight="bold", linespacing=1.3)
    for y_top in [1.45, 2.55, 3.65, 4.75]:
        ax2.annotate("", xy=(5.0, y_top + 0.14), xytext=(5.0, y_top - 0.04),
                     arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.3))

    save_rgb(fig, "fig1_1_prototype_yield_and_stages.png")
    y1_50 = 0.5 ** (1.0 / 8.0)
    y1_80 = 0.8 ** (1.0 / 8.0)
    print(f"8-site yield=50% needs Y1={y1_50*100:.2f}% | 80% needs Y1={y1_80*100:.2f}%")
    print(f"Y1=90% gives Y8={(0.9**8)*100:.2f}%")
