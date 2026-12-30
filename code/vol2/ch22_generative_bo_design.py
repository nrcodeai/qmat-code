"""
Chapter 11 — Generative AI for Semiconductor Design (Project P11 Core)
Volume II, Part II | Q-MAT: Building Affordable Quantum Computers

Implements:
  1. Analytical Expected Improvement (EI) acquisition function for GP BO.
  2. Exact 2D non-dominated Pareto front extraction and hypervolume (HV) tracker.
  3. SUN (Stable, Unique, Novel) attrition funnel visualization (next chat).
"""
from pathlib import Path
import numpy as np
from scipy.stats import norm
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

def expected_improvement(mu, sigma, f_best):
    mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)
    ei = np.zeros_like(mu)
    mask = sigma > 1e-12
    z = (mu[mask] - f_best) / sigma[mask]
    ei[mask] = (mu[mask] - f_best) * norm.cdf(z) + sigma[mask] * norm.pdf(z)
    return ei

def pareto_front_min2d(points):
    """Return non-dominated subset minimizing both objectives (obj1, obj2)."""
    pts = np.asarray(points, float)
    keep = np.ones(len(pts), dtype=bool)
    for i, p in enumerate(pts):
        if keep[i]:
            dominated = np.all(pts <= p, axis=1) & np.any(pts < p, axis=1)
            if np.any(dominated):
                keep[i] = False
    pf = pts[keep]
    return pf[np.argsort(pf[:, 0])]

def hypervolume_min2d(pf, ref):
    """Exact 2D hypervolume dominated by a minimization Pareto front wrt ref."""
    if len(pf) == 0:
        return 0.0
    pf = pf[np.argsort(pf[:, 0])]
    hv = 0.0
    y_prev = ref[1]
    for x, y in pf:
        if x < ref[0] and y < y_prev:
            hv += (ref[0] - x) * (y_prev - y)
            y_prev = y
    return float(hv)

def render_figures():
    rng = np.random.default_rng(7)
    pts = np.column_stack([rng.uniform(0.0, 0.25, 80), rng.uniform(0.1, 1.0, 80)])
    pf = pareto_front_min2d(pts)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.8))
    fig.subplots_adjust(wspace=0.30)
    ax1.scatter(pts[:, 0], pts[:, 1], s=22, color=GRID_COL, label="Evaluated candidates")
    ax1.step(pf[:, 0], pf[:, 1], where="post", color=NAVY, lw=2.0, label="Pareto front")
    ax1.scatter(pf[:, 0], pf[:, 1], s=42, color=AMBER, zorder=5)
    ax1.set_xlabel(r"$E_{\mathrm{hull}}$ (eV/atom, minimize)")
    ax1.set_ylabel("Normalized cost / spin penalty (minimize)")
    ax1.set_title("(a) Multi-Objective Pareto Frontier [COMP]")
    ax1.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax1.legend(fontsize=7.3)

    # Illustrative HV convergence BO vs Random
    iters = np.arange(1, 26)
    hv_rand = np.maximum.accumulate([hypervolume_min2d(pareto_front_min2d(pts[: max(2, k * 2)]), (0.28, 1.1)) for k in iters])
    hv_bo = np.minimum(hv_rand[-1] * 1.12, hv_rand[0] + (hv_rand[-1] * 1.12 - hv_rand[0]) * (1 - np.exp(-iters / 6.0)))
    ax2.plot(iters, hv_bo, color=TEAL, lw=2.1, label="Multi-objective BO (conceptual)")
    ax2.plot(iters, hv_rand, color=SLATE, lw=1.8, ls="--", label="Random sampling")
    ax2.set_xlabel("Oracle iteration $t$")
    ax2.set_ylabel("Hypervolume HV$(P_t, \\mathbf{r})$")
    ax2.set_title("(b) Hypervolume Convergence Comparison")
    ax2.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax2.legend(fontsize=7.3)
    save_opaque_rgb_png(fig, FIG_DIR / "fig22_1_bo_and_pareto_hv.png")

    gates = ["Generated", "Valid\ngeometry", "Unique", "Novel", "DFT\nE_hull", "Phonon\nstable"]
    fracs = [100, 74, 52, 31, 12, 6]  # illustrative attrition funnel (percentages)
    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    ax.bar(gates, fracs, color=[SLATE, SLATE, TEAL, TEAL, AMBER, NAVY])
    ax.set_ylabel("Surviving fraction (%, illustrative)")
    ax.set_title("SUN + Dynamical Stability Validation Gate Funnel")
    ax.grid(True, axis="y", color=GRID_COL, ls="--", lw=0.5)
    save_opaque_rgb_png(fig, FIG_DIR / "fig22_2_sun_validation_gate.png")

if __name__ == "__main__":
    print("EI sanity check:", round(float(expected_improvement([1.2], [0.4], 1.0)[0]), 4))
    render_figures()
    print("Ch. 11 figures generated.")
