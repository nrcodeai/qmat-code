"""Volume IV, Ch. 6 — IP, Scientific Publication & FAIR Statistical Integrity."""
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
    m = np.arange(1, 51)
    alpha = 0.05
    fwer_uncorr = 1.0 - (1.0 - alpha) ** m
    bonf_p = alpha / m

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0))
    fig.subplots_adjust(wspace=0.28)
    ax1.plot(m, fwer_uncorr * 100, color=RED_ACC, lw=2.2, label="Uncorrected ($1 - 0.95^m$)")
    ax1.axhline(5.0, color=TEAL, ls="--", lw=1.6, label="Bonferroni / controlled FWER (5%)")
    ax1.scatter([20], [(1 - 0.95 ** 20) * 100], s=50, color=NAVY, zorder=5)
    ax1.annotate(f"m=20: {(1-0.95**20)*100:.1f}%!\n(false discovery)",
                 xy=(20, (1 - 0.95 ** 20) * 100), xytext=(24, 48),
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2),
                 fontsize=7.3, color=NAVY, fontweight="bold")
    ax1.set_xlabel("Number of screened hypotheses / materials $m$")
    ax1.set_ylabel("Family-wise false-positive rate (%)")
    ax1.set_title("(a) Multiple-Testing Inflation Risk")
    ax1.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax1.legend(fontsize=7.2, loc="lower right")

    cats = ["Findable\n(DOI/ID)", "Accessible\n(Open Repo)", "Interoperable\n(CIF/GDS/JSON)", "Reusable\n(License/Env)"]
    scores = [100, 90, 95, 85]
    ax2.bar(cats, scores, color=[NAVY, TEAL, TEAL, AMBER], width=0.58)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Illustrative checklist score (%)")
    ax2.set_title("(b) FAIR Release Readiness Target [QMAT]")
    ax2.grid(True, axis="y", color=GRID_COL, ls="--", lw=0.5)
    for i, s in enumerate(scores):
        ax2.text(i, s + 2.5, f"{s}%", ha="center", va="bottom", fontsize=7.6, color=NAVY, fontweight="bold")

    save_rgb(fig, "fig6_1_fair_and_fdr_control.png")
    print(f"m=20 uncorrected FWER={(1-0.95**20)*100:.2f}% | Bonferroni alpha/20={0.05/20:.4f}")
