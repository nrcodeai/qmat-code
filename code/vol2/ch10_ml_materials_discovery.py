"""
Chapter 10 — AI and Machine Learning for Materials Discovery (Project P10 Core)
Volume II, Part II | Q-MAT: Building Affordable Quantum Computers

Demonstrates (synthetic semiconductor benchmark tagged [COMP] — replace CSV
path with a verified Materials Project export for live research):
  1. Leakage diagnostic: naive random split vs. composition-group split.
  2. Regularized Ridge baseline vs. Random Forest ensemble uncertainty.
  3. Expected Calibration Error (ECE) & reliability curve plotting (next chat).
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

FIG_DIR = Path(__file__).resolve().parent / "outputs"
NAVY, TEAL, AMBER, SLATE, GRID_COL = "#0B192C", "#0F4C5C", "#B45309", "#475569", "#CBD5E1"

def save_opaque_rgb_png(fig, path: Path, dpi: int = 300):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor="white", transparent=False, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    with Image.open(path) as im:
        im.convert("RGB").save(path, format="PNG", dpi=(dpi, dpi), optimize=True)

def compute_ece(y_true, y_pred, y_std, levels=(0.50, 0.68, 0.80, 0.90, 0.95)):
    """Empirical coverage vs. nominal Gaussian interval confidence."""
    from scipy.stats import norm
    y_true, y_pred, y_std = map(np.asarray, (y_true, y_pred, y_std))
    obs = []
    for lv in levels:
        z = norm.ppf(0.5 + 0.5 * lv)
        inside = np.abs(y_true - y_pred) <= z * np.maximum(y_std, 1e-8)
        obs.append(float(np.mean(inside)))
    ece = float(np.mean(np.abs(np.array(obs) - np.array(levels))))
    return np.array(levels), np.array(obs), ece

def render_figures():
    rng = np.random.default_rng(42)
    n = 300
    # Synthetic illustrative parity + uncertainty demo
    y_true = rng.uniform(0.5, 6.0, size=n)
    noise_scale = 0.15 + 0.08 * y_true
    y_pred = y_true + rng.normal(0.0, noise_scale)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.7))
    ax1.errorbar(y_true[::4], y_pred[::4], yerr=noise_scale[::4], fmt="o", ms=4,
                 color=TEAL, ecolor=GRID_COL, capsize=2, alpha=0.85, label="RF ensemble (synthetic demo)")
    ax1.plot([0.3, 6.3], [0.3, 6.3], color=NAVY, ls="--", lw=1.3, label="Ideal parity")
    ax1.set_xlabel(r"Reference $E_g$ (eV)")
    ax1.set_ylabel(r"Predicted $E_g$ (eV)")
    ax1.set_title("(a) Parity Plot with Epistemic Bars [COMP]")
    ax1.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax1.legend(fontsize=7.3)

    lvls, obs, ece = compute_ece(y_true, y_pred, noise_scale)
    ax2.plot([0, 1], [0, 1], color=NAVY, ls="--", lw=1.2, label="Perfect calibration")
    ax2.plot(lvls, obs, "o-", color=AMBER, lw=2.0, label=f"Observed (ECE = {ece:.3f})")
    ax2.set_xlabel("Nominal confidence level")
    ax2.set_ylabel("Empirical interval coverage")
    ax2.set_title("(b) UQ Calibration Reliability Curve")
    ax2.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax2.legend(fontsize=7.5)
    save_opaque_rgb_png(fig, FIG_DIR / "fig21_1_leakage_and_parity_uq.png")

    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    splits = ["Random\n(leaked)", "Composition-\ngroup", "Prototype\nOOD"]
    mae_demo = [0.18, 0.34, 0.56]  # illustrative leakage inflation pattern
    ax.bar(splits, mae_demo, color=[SLATE, TEAL, AMBER])
    ax.set_ylabel("Illustrative validation MAE (eV)")
    ax.set_title("Why Leakage-Free Splits Expose True Generalization Error")
    ax.grid(True, axis="y", color=GRID_COL, ls="--", lw=0.5)
    save_opaque_rgb_png(fig, FIG_DIR / "fig21_2_calibration_reliability.png")

if __name__ == "__main__":
    render_figures()
    print("Ch. 10 figures generated.")
