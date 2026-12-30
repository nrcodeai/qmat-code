"""Volume IV, Ch. 4 — Reliability & Scalability (Weibull Survival & DR Availability)."""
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
    t_cyc = np.linspace(0, 120, 300)
    eta = 60.0  # characteristic life (thermal cycles, illustrative)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0))
    fig.subplots_adjust(wspace=0.28)

    for beta, col, ls, lbl in [(0.7, AMBER, "--", "$\\beta=0.7$ (infant mortality)"),
                               (1.0, TEAL, ":", "$\\beta=1.0$ (random / constant $\\lambda$)"),
                               (2.5, NAVY, "-", "$\\beta=2.5$ (fatigue wear-out)")]:
        R = np.exp(-((t_cyc / eta) ** beta))
        ax1.plot(t_cyc, R * 100, color=col, ls=ls, lw=2.1, label=lbl)
    ax1.axvline(eta, color=SLATE, ls=":", lw=0.9)
    ax1.text(eta + 2, 42, "$\\eta = 60$\ncycles", fontsize=7.0, color=SLATE)
    ax1.set_xlabel("300 K $\\leftrightarrow$ 20 mK thermal cycles [HYP]")
    ax1.set_ylabel("Survival reliability $R(t)$ (%)")
    ax1.set_title("(a) Weibull Reliability Curves")
    ax1.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax1.legend(fontsize=7.1, loc="upper right")

    mttr_days = np.linspace(0.5, 14.0, 200)
    for mtbf_d, col, ls, lbl in [(30.0, RED_ACC, "--", "MTBF = 30 days"),
                                 (90.0, TEAL, "-", "MTBF = 90 days"),
                                 (180.0, NAVY, "-.", "MTBF = 180 days")]:
        avail = mtbf_d / (mtbf_d + mttr_days)
        ax2.plot(mttr_days, avail * 100, color=col, ls=ls, lw=2.1, label=lbl)
    ax2.axvline(7.0, color=AMBER, ls="--", lw=1.0, label="7-day DR warm/cool MTTR")
    ax2.set_xlabel("Mean Time To Repair / Cooldown (days)")
    ax2.set_ylabel("System availability $A$ (%)")
    ax2.set_title("(b) Cryogenic Repair Downtime Impact")
    ax2.set_ylim(65, 101)
    ax2.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax2.legend(fontsize=7.1, loc="lower left")

    save_rgb(fig, "fig4_1_weibull_and_availability.png")
    print(f"A(MTBF=90d, MTTR=7d)={90/(90+7)*100:.2f}% | A(MTBF=30d, MTTR=7d)={30/(30+7)*100:.2f}%")
