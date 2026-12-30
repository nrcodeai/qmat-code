"""Volume III, Ch. 2 — Semiconductor Quantum Device Fabrication (Yield & Rayleigh CD)."""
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

if __name__ == "__main__":
    # Defect density D0 = 0.5 cm^-2 across die area A (cm^2)
    A = np.linspace(0.05, 4.0, 200)
    D0 = 0.5
    x = D0 * A
    y_poisson = np.exp(-x)
    y_murphy = ((1.0 - np.exp(-x)) / x) ** 2
    alpha = 2.0  # negative-binomial clustering parameter
    y_negbin = (1.0 + x / alpha) ** (-alpha)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8))
    fig.subplots_adjust(wspace=0.30)
    ax1.plot(A, y_poisson * 100, color=RED_ACC, lw=2.0, ls="--", label="Poisson ($e^{-D_0 A}$)")
    ax1.plot(A, y_murphy * 100, color=NAVY, lw=2.0, label="Murphy (1964)")
    ax1.plot(A, y_negbin * 100, color=TEAL, lw=2.1, label="Neg.-Binomial ($\\alpha=2$)")
    ax1.set_xlabel("Die area $A$ (cm$^2$)")
    ax1.set_ylabel("Functional die yield $Y$ (%)")
    ax1.set_title("(a) Yield Models ($D_0 = 0.5$ cm$^{-2}$)")
    ax1.set_ylim(0, 102)
    ax1.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax1.legend(fontsize=7.3)

    # Panel (b): Rayleigh CD = k1 * lambda / NA (nm)
    modes = ["i-line\n(365 nm,\nNA=0.6)", "KrF\n(248 nm,\nNA=0.8)", "ArF dry\n(193 nm,\nNA=0.93)",
             "ArF imm.\n(193 nm,\nNA=1.35)", "EUV\n(13.5 nm,\nNA=0.33)"]
    cds = [0.4 * 365 / 0.6, 0.4 * 248 / 0.8, 0.4 * 193 / 0.93, 0.4 * 193 / 1.35, 0.4 * 13.5 / 0.33]
    ax2.bar(modes, cds, color=[SLATE, SLATE, TEAL, NAVY, AMBER])
    ax2.set_ylabel("Min half-pitch CD ($k_1 = 0.4$, nm)")
    ax2.set_title("(b) Rayleigh Lithography Resolution Limit")
    ax2.tick_params(axis="x", labelsize=6.8)
    ax2.grid(True, axis="y", color=GRID_COL, ls="--", lw=0.5)
    for i, c in enumerate(cds):
        ax2.text(i, c + 6, f"{c:.0f} nm", ha="center", va="bottom", fontsize=6.7, color=NAVY, fontweight="bold")
    save_rgb(fig, "fig2_1_yield_models_and_rayleigh.png")
    print(f"A=1.0 cm^2, D0=0.5: Poisson={np.exp(-0.5)*100:.1f}%, Murphy={((1-np.exp(-0.5))/0.5)**2*100:.1f}%, NegBin={((1+0.5/2)**-2)*100:.1f}%")
