"""
Chapter 12 — Q-MAT Discovery Engine Architecture Diagram Generator
Volume II, Part II | Ready to emit opaque RGB 300 DPI PNG in next chat.
"""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

FIG_DIR = Path(__file__).resolve().parent / "outputs"
NAVY, TEAL, AMBER, SLATE, LIGHT_BG, GRID_COL = "#0B192C", "#0F4C5C", "#B45309", "#475569", "#F8FAFC", "#CBD5E1"

def save_opaque_rgb_png(fig, path: Path, dpi: int = 300):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor="white", transparent=False, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    with Image.open(path) as im:
        im.convert("RGB").save(path, format="PNG", dpi=(dpi, dpi), optimize=True)

def render_figures():
    fig, ax = plt.subplots(figsize=(9.4, 3.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis("off")
    ax.set_title("Q-MAT Discovery Engine MVP — Provenance DAG Architecture", fontweight="bold", color=NAVY, pad=8)
    boxes = [
        (0.2, 2.0, 1.8, 1.5, SLATE, "Seed Data\nMP / CIF /\nLab Lots"),
        (2.35, 2.0, 1.8, 1.5, TEAL, "ETL & Dedup\nSMACT / CMOS\nTag Check"),
        (4.5, 2.0, 1.9, 1.5, NAVY, "3NF Database\nSQLite / PG\n+ Epistemic Tags"),
        (6.75, 2.0, 1.9, 1.5, AMBER, "QE/LAMMPS &\nML Registry\nSHA-256 Cache"),
        (9.0, 2.0, 2.7, 1.5, TEAL, "Pareto Ranker,\nFastAPI Service\n& Export Archive"),
    ]
    for x, y, w, h, col, txt in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", facecolor=col, edgecolor="white"))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", color="white", fontsize=7.2, fontweight="bold")
    for x1, x2 in [(2.05, 2.30), (4.20, 4.45), (6.45, 6.70), (8.70, 8.95)]:
        ax.annotate("", xy=(x2, 2.75), xytext=(x1, 2.75), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.7))
    ax.add_patch(FancyBboxPatch((0.5, 0.25), 11.0, 1.15, boxstyle="round,pad=0.08", facecolor=LIGHT_BG, edgecolor=GRID_COL))
    ax.text(6.0, 0.82,
            "Mandatory Reproducibility Artifacts:\n"
            "dataset_manifest.json  |  dft_provenance_manifest.json  |  ml_model_card.md  |  UQ (μ, σ)  |  failed_candidates_log.csv",
            ha="center", va="center", color=NAVY, fontsize=6.6, fontweight="bold", linespacing=1.55)
    save_opaque_rgb_png(fig, FIG_DIR / "fig23_1_qmat_engine_architecture.png")

if __name__ == "__main__":
    render_figures()
    print("Ch. 12 architecture figure generated.")
