"""Volume IV, Ch. 7 — Establishing a Quantum Hardware R&D Lab (CPM Launch & Runway)."""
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
    # 24-month illustrative CPM schedule (Tier 1 -> Tier 2 lab launch, no currency quotes)
    tasks = [
        ("First 4 K Run & SAT", 17, 7, NAVY),
        ("MPW Test-Die Return", 11, 8, AMBER),
        ("4 K Cryocooler Lead Time", 4, 13, RED_ACC),
        ("Tier-1 Bench & 77 K Dip", 3, 7, TEAL),
        ("RFQ & Core Hiring", 1, 5, TEAL),
        ("Facility, Power & EHS", 0, 5, SLATE),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    fig.subplots_adjust(wspace=0.28)
    for i, (name, start, dur, col) in enumerate(tasks):
        ax1.barh(i, dur, left=start, height=0.56, color=col)
    ax1.set_yticks(range(len(tasks)))
    ax1.set_yticklabels([t[0] for t in tasks], fontsize=7.6)
    ax1.set_xlabel("Launch timeline (months)")
    ax1.set_xlim(0, 25)
    ax1.set_title("(a) 24-Month Critical-Path Plan [HYP]")
    ax1.grid(True, axis="x", color=GRID_COL, ls="--", lw=0.5)

    # Normalized cash-runway Monte Carlo (starting capital = 100%, monthly burn ~ 3.8% +/- 0.5%)
    rng = np.random.default_rng(21)
    months = np.arange(0, 25)
    sims = np.zeros((300, 25))
    sims[:, 0] = 100.0
    for m in range(1, 25):
        burn = rng.normal(3.8, 0.55, 300)
        sims[:, m] = np.maximum(0.0, sims[:, m - 1] - burn)
    med = np.median(sims, axis=0)
    p10 = np.percentile(sims, 10, axis=0)
    p90 = np.percentile(sims, 90, axis=0)
    ax2.fill_between(months, p10, p90, color=TEAL, alpha=0.22, label="P10–P90 band [HYP]")
    ax2.plot(months, med, color=NAVY, lw=2.2, label="Median runway")
    ax2.axhline(15, color=RED_ACC, ls="--", lw=1.1, label="15% contingency reserve")
    ax2.set_xlabel("Elapsed time (months)")
    ax2.set_ylabel("Remaining budget (%)")
    ax2.set_title("(b) Normalized Runway Monte Carlo")
    ax2.set_ylim(0, 105)
    ax2.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax2.legend(fontsize=7.2, loc="lower left")

    save_rgb(fig, "fig7_1_lab_cpm_and_burn.png")
    print(f"Month 24 median remaining={med[-1]:.1f}% (P10={p10[-1]:.1f}%, P90={p90[-1]:.1f}%)")
