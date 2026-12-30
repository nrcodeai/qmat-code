"""Volume IV, Ch. 5 — Q-MAT Original Research Programme (Statistical Power & DoE Sample Size)."""
from pathlib import Path
import numpy as np
from scipy.stats import norm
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

def required_n(delta, sigma, alpha=0.05, power=0.80):
    z_a = norm.ppf(1.0 - alpha / 2.0)
    z_b = norm.ppf(power)
    return 2.0 * ((z_a + z_b) * sigma / delta) ** 2

if __name__ == "__main__":
    n_arr = np.arange(2, 42)
    sigma = 0.20  # 20% die-to-die coefficient of variation
    z_a = norm.ppf(0.975)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0))
    fig.subplots_adjust(wspace=0.28)
    for delta, col, ls, lbl in [(0.20, SLATE, "--", "20% gain ($\\Delta/\\sigma = 1.0$)"),
                                (0.30, TEAL, "-", "30% gain ($\\Delta/\\sigma = 1.5$)"),
                                (0.50, NAVY, "-.", "50% gain ($\\Delta/\\sigma = 2.5$)")]:
        pwr = norm.cdf(delta / (sigma * np.sqrt(2.0 / n_arr)) - z_a)
        ax1.plot(n_arr, pwr * 100, color=col, ls=ls, lw=2.1, label=lbl)
    ax1.axhline(80, color=AMBER, ls="--", lw=1.1, label="80% power standard")
    ax1.set_xlabel("Tested dies per arm $n$ (control vs. variant)")
    ax1.set_ylabel("Statistical power $1 - \\beta$ (%)")
    ax1.set_title("(a) A/B Wafer Power Curve ($\\alpha=0.05, \\sigma=20\\%$)")
    ax1.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax1.legend(fontsize=7.2, loc="lower right")

    effects = np.linspace(0.15, 0.60, 100)
    n_req = required_n(effects, sigma)
    ax2.plot(effects * 100, n_req, color=NAVY, lw=2.2)
    n30 = required_n(0.30, 0.20)
    ax2.scatter([30], [n30], s=60, color=AMBER, zorder=5)
    ax2.annotate(f"30% gain:\n$n \\approx {np.ceil(n30):.0f}$ dies/arm",
                 xy=(30, n30), xytext=(39, n30 + 6),
                 arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.2),
                 fontsize=7.4, color=AMBER, fontweight="bold")
    ax2.set_xlabel("Minimum detectable relative gain $\\Delta$ (%)")
    ax2.set_ylabel("Required dies per arm $n$ (80% power)")
    ax2.set_title("(b) Sample Size vs. Effect Size [COMP]")
    ax2.grid(True, color=GRID_COL, ls="--", lw=0.5)

    save_rgb(fig, "fig5_1_statistical_power_curves.png")
    print(f"delta=30%, sigma=20%, alpha=0.05, power=80% -> n={n30:.2f} (ceil={int(np.ceil(n30))}) dies/arm")
    print(f"delta=20% -> ceil={int(np.ceil(required_n(0.20, 0.20)))} | delta=50% -> ceil={int(np.ceil(required_n(0.50, 0.20)))}")
