"""Volume III, Ch. 10 — Tiered Quantum Hardware Research Lab (Project P17: Tiers & O2 Safety)."""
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
    # Enclosed room oxygen depletion after complete LN2 boil-off (1 L LN2 -> ~694 L N2 gas at 20 C)
    v_ln2_L = np.linspace(0, 60, 200)
    v_gas_m3 = v_ln2_L * 0.694  # approximate 1:694 liquid-to-gas expansion ratio for N2
    room_m3 = 80.0              # illustrative small 80 m^3 sealed lab (5m x 5m x 3.2m)
    o2_pct_sealed = 20.9 * (room_m3 / (room_m3 + v_gas_m3))  # displaced well-mixed model

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8))
    fig.subplots_adjust(wspace=0.28)
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 6.2)
    ax1.axis("off")
    ax1.set_title("(a) 4-Tier Progressive Lab Architecture", pad=6)
    tiers = [
        (0.2, 0.5, 9.6, 1.15, SLATE, "TIER 0 — CAD, DFT & AI Workstation\nQE, LAMMPS, PyTorch, KLayout, gdsfactory"),
        (0.2, 1.9, 9.6, 1.15, TEAL,  "TIER 1 — Room-Temp / 77 K Lab\nSMU, VNA, Scope, 4-pt Hall, LN2 Dip, MZI Optics"),
        (0.2, 3.3, 9.6, 1.15, AMBER, "TIER 2 — 4 K Cryocooler & Core Metrology\nGM/PT Cryostat, Cryo-LNA, XRD / AFM / SEM"),
        (0.2, 4.7, 9.6, 1.15, NAVY,  "TIER 3 — Cleanroom / MPW & 10 mK DR\nFoundry Shuttles, Dilution Fridge, QPU Bench"),
    ]
    for x, y, w, h, col, txt in tiers:
        ax1.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", facecolor=col, edgecolor="white"))
        ax1.text(x + w / 2, y + h / 2, txt, ha="center", va="center", color="white", fontsize=6.9,
                 fontweight="bold", linespacing=1.35)

    ax2.plot(v_ln2_L, o2_pct_sealed, color=NAVY, lw=2.1, label="Well-mixed sealed room (80 m$^3$)")
    ax2.axhline(19.5, color=RED_ACC, ls="--", lw=1.3, label="OSHA O$_2$-deficiency threshold (19.5%)")
    ax2.set_xlabel("Evaporated LN$_2$ spill volume (liters)")
    ax2.set_ylabel("Resulting O$_2$ concentration (%)")
    ax2.set_title("(b) Cryogenic O$_2$-Depletion Hazard [EHS]")
    ax2.set_ylim(13.0, 21.6)
    ax2.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax2.legend(fontsize=7.2)
    save_rgb(fig, "fig10_1_lab_tiers_and_o2_hazard.png")
    v_alarm = room_m3 * (20.9 / 19.5 - 1.0) / 0.694
    print(f"80 m^3 sealed room hits 19.5% O2 after ~{v_alarm:.1f} L LN2 full boil-off!")
