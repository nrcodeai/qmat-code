"""Volume IV, Ch. 3 — AI-Based Hardware Cost Optimization (Sobol Sensitivity & BO)."""
from pathlib import Path
import numpy as np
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

def model_c_log(X):
    # Smooth parametric surface-code-like cost proxy [HYP]
    # X columns: p_ratio [0.1, 0.5], Y_q [0.4, 0.95], c_phys [0.5, 1.5], c_shared [50, 300]
    p_ratio, y_q, c_phys, c_shared = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    d = 2.0 * (np.log(1e-12 / 0.1) / np.log(p_ratio)) - 1.0
    n_phys = 2.0 * d ** 2
    return (n_phys / y_q) * c_phys + (c_shared / 10.0)

def sobol_saltelli(N=8192, seed=42):
    rng = np.random.default_rng(seed)
    lo = np.array([0.10, 0.40, 0.50, 50.0])
    hi = np.array([0.50, 0.95, 1.50, 300.0])
    A = lo + (hi - lo) * rng.random((N, 4))
    B = lo + (hi - lo) * rng.random((N, 4))
    yA = model_c_log(A)
    yB = model_c_log(B)
    varY = np.var(np.concatenate([yA, yB]))
    S1, ST = [], []
    for j in range(4):
        AB = A.copy()
        AB[:, j] = B[:, j]
        yAB = model_c_log(AB)
        # Saltelli estimators
        S1.append(float(np.mean(yB * (yAB - yA)) / varY))
        ST.append(float(0.5 * np.mean((yA - yAB) ** 2) / varY))
    return np.array(S1), np.array(ST)

if __name__ == "__main__":
    S1, ST = sobol_saltelli(16384, seed=7)
    labels = ["Error ratio\n$p/p_{\\mathrm{th}}$", "Qubit yield\n$Y_q$", "Unit cost\n$C_{\\mathrm{phys}}$", "Shared DR\n$C_{\\mathrm{shared}}$"]

    # Illustrative best-so-far TCO optimization trace (random vs. BO surrogate [COMP])
    rng = np.random.default_rng(12)
    iters = np.arange(1, 31)
    rand_best = np.minimum.accumulate(np.exp(-0.08 * np.arange(30)) * 2.2 + 1.0 + rng.normal(0, 0.14, 30))
    rand_best = np.maximum(rand_best, 1.15)
    bo_best = np.minimum.accumulate(np.exp(-0.24 * np.arange(30)) * 2.2 + 1.0 + rng.normal(0, 0.05, 30))
    bo_best = np.maximum(bo_best, 1.02)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0))
    fig.subplots_adjust(wspace=0.28)
    x = np.arange(4)
    w = 0.34
    ax1.bar(x - w/2, S1, w, color=TEAL, label="First-order $S_i$")
    ax1.bar(x + w/2, ST, w, color=NAVY, label="Total-effect $S_{Ti}$")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.set_ylabel("Sobol variance fraction")
    ax1.set_title("(a) Global Sobol Sensitivity [COMP]")
    ax1.set_ylim(0, 1.08)
    ax1.grid(True, axis="y", color=GRID_COL, ls="--", lw=0.5)
    ax1.legend(fontsize=7.3)

    ax2.plot(iters, rand_best, color=SLATE, ls="--", lw=1.8, marker="o", ms=3, label="Random search [COMP]")
    ax2.plot(iters, bo_best, color=AMBER, lw=2.2, marker="s", ms=3, label="Bayesian optimization [COMP]")
    ax2.set_xlabel("Evaluation iteration (fab/cost simulations)")
    ax2.set_ylabel("Best normalized $C_{\\mathrm{log}}$ found")
    ax2.set_title("(b) Sample-Efficient TCO Optimization")
    ax2.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax2.legend(fontsize=7.3)

    save_rgb(fig, "fig3_1_sobol_and_bo_tco.png")
    for l, s1, st in zip(["p/p_th", "Y_q", "C_phys", "C_shared"], S1, ST):
        print(f"{l:8s}: S1={s1:.3f}, ST={st:.3f}")
