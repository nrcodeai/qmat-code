"""Volume III, Ch. 7 — Designing a Small Prototype Qubit Processor (Project P16 CAD Studio)."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from PIL import Image

FIG_DIR = Path(__file__).resolve().parent / "outputs"
NAVY, TEAL, AMBER, SLATE, LIGHT_BG, GRID_COL = "#0B192C", "#0F4C5C", "#B45309", "#475569", "#F8FAFC", "#CBD5E1"
C_LIGHT = 299792458.0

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
    fr_ghz = np.linspace(3.5, 9.0, 200)
    eps_eff = (1.0 + 11.7) / 2.0  # approx CPW on high-R Si (6.35)
    lr_mm = (C_LIGHT / (4.0 * fr_ghz * 1e9 * np.sqrt(eps_eff))) * 1e3

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.85))
    fig.subplots_adjust(wspace=0.28)
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.axis("off")
    ax1.set_title("(a) 5×5 mm Prototype Test-Die Floorplan", pad=6)
    ax1.add_patch(Rectangle((0.6, 0.6), 8.8, 8.8, facecolor=LIGHT_BG, edgecolor=NAVY, lw=2.0))
    # Launch pads on perimeter
    for px in [2.0, 3.8, 5.6, 7.4]:
        ax1.add_patch(Rectangle((px - 0.35, 0.85), 0.70, 0.70, facecolor=AMBER, edgecolor="white"))
        ax1.add_patch(Rectangle((px - 0.35, 8.45), 0.70, 0.70, facecolor=AMBER, edgecolor="white"))
    # Core 2-qubit block
    ax1.add_patch(FancyBboxPatch((2.6, 3.6), 4.8, 2.8, boxstyle="round,pad=0.12", facecolor=TEAL, edgecolor=NAVY, lw=1.2))
    ax1.text(5.0, 5.0, "1–2 Qubit Core\n+ Coupler & Readout\n(Spin / SC / Photonic)", ha="center", va="center", color="white", fontsize=6.7, fontweight="bold")
    # Witness structures
    ax1.add_patch(Rectangle((1.2, 6.8), 3.2, 1.1, facecolor=NAVY, edgecolor="white"))
    ax1.text(2.8, 7.35, "Witness Res./Spiral", ha="center", va="center", color="white", fontsize=5.8, fontweight="bold")
    ax1.add_patch(Rectangle((5.6, 6.8), 3.2, 1.1, facecolor=SLATE, edgecolor="white"))
    ax1.text(7.2, 7.35, "Hall / TLM / Test JJ", ha="center", va="center", color="white", fontsize=5.8, fontweight="bold")
    ax1.add_patch(Rectangle((1.2, 2.1), 3.2, 1.0, facecolor=SLATE, edgecolor="white"))
    ax1.text(2.8, 2.6, "CD / Overlay Marks", ha="center", va="center", color="white", fontsize=5.8, fontweight="bold")
    ax1.add_patch(Rectangle((5.6, 2.1), 3.2, 1.0, facecolor=NAVY, edgecolor="white"))
    ax1.text(7.2, 2.6, "Die ID & Align Keys", ha="center", va="center", color="white", fontsize=5.8, fontweight="bold")

    ax2.plot(fr_ghz, lr_mm, color=NAVY, lw=2.1, label="High-$R$ Si ($\\varepsilon_{\\mathrm{eff}}=6.35$)")
    fr_ref = 6.5
    lr_ref = (C_LIGHT / (4.0 * fr_ref * 1e9 * np.sqrt(eps_eff))) * 1e3
    ax2.scatter([fr_ref], [lr_ref], color=AMBER, s=48, zorder=5)
    ax2.annotate(f"6.5 GHz:\n{lr_ref:.2f} mm", xy=(fr_ref, lr_ref), xytext=(6.9, 6.2),
                 fontsize=7.3, color=AMBER, fontweight="bold", arrowprops=dict(arrowstyle="->", color=AMBER, lw=0.9))
    ax2.set_xlabel("Target resonance frequency $f_r$ (GHz)")
    ax2.set_ylabel("Quarter-wave CPW length $l_r$ (mm)")
    ax2.set_title("(b) CPW Quarter-Wave Resonator Length")
    ax2.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax2.legend(fontsize=7.3)
    save_rgb(fig, "fig7_1_cpw_and_prototype_floorplan.png")
    print(f"Quarter-wave CPW on Si @ 6.5 GHz = {lr_ref:.3f} mm (eps_eff={eps_eff:.2f})")
