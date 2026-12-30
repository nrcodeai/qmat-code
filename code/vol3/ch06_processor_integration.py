"""Volume III, Ch. 6 — Quantum Processor Integration (Calibration DAG & Jitter Budget)."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

FIG_DIR = Path(__file__).resolve().parent / "outputs"
NAVY, TEAL, AMBER, SLATE, LIGHT_BG, GRID_COL = "#0B192C", "#0F4C5C", "#B45309", "#475569", "#F8FAFC", "#CBD5E1"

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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    fig.subplots_adjust(wspace=0.22)
    ax1.set_xlim(-0.1, 10.6)
    ax1.set_ylim(0.5, 5.8)
    ax1.axis("off")
    ax1.set_title("(a) Automated Calibration DAG Schematic", pad=6)
    nodes = [
        (0.1, 3.6, "1. Pinchoff &\nContinuity", SLATE),
        (2.8, 3.6, "2. Dot Form &\nCharge Lock", TEAL),
        (5.5, 3.6, "3. Rabi & Pi\nPulse Cal.", NAVY),
        (8.2, 3.6, "4. Ramsey &\nFreq. Track", TEAL),
        (2.8, 1.1, "Fault Triage\n(open / short)", AMBER),
        (5.5, 1.1, "5. 2Q Gate &\nCZ Tune-Up", NAVY),
        (8.2, 1.1, "6. RB / Readout\nJSON Export", TEAL),
    ]
    for x, y, txt, col in nodes:
        ax1.add_patch(FancyBboxPatch((x, y), 2.15, 1.32, boxstyle="round,pad=0.06", facecolor=col, edgecolor="white"))
        ax1.text(x + 1.075, y + 0.66, txt, ha="center", va="center", color="white", fontsize=5.8, fontweight="bold")
    for x1, y1, x2, y2 in [(2.32, 4.26, 2.73, 4.26), (5.02, 4.26, 5.43, 4.26), (7.72, 4.26, 8.13, 4.26),
                           (9.27, 3.53, 6.57, 2.49), (7.72, 1.76, 8.13, 1.76), (1.17, 3.53, 2.73, 1.76)]:
        ax1.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2))

    # Panel (b): RSS Timing Jitter Budget (ps)
    sources = ["Ref. Clock", "PLL / LO", "DAC/AWG", "Cable\nSkew", "RSS Total"]
    vals_ps = [2.0, 5.0, 8.0, 3.5]
    rss = float(np.sqrt(sum(v ** 2 for v in vals_ps)))
    vals_all = vals_ps + [rss]
    ax2.bar(sources, vals_all, color=[SLATE, TEAL, TEAL, SLATE, NAVY])
    ax2.set_ylabel("Timing jitter $\\sigma_t$ (ps, illustrative)")
    ax2.set_title("(b) RSS System Timing-Jitter Budget")
    ax2.grid(True, axis="y", color=GRID_COL, ls="--", lw=0.5)
    for i, v in enumerate(vals_all):
        ax2.text(i, v + 0.25, f"{v:.1f} ps", ha="center", va="bottom", fontsize=6.9, color=NAVY, fontweight="bold")
    save_rgb(fig, "fig6_1_calibration_dag_and_jitter.png")
    print(f"RSS total jitter = {rss:.2f} ps")
