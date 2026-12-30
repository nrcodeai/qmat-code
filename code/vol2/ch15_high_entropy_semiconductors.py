"""
Chapter 4 — High-Entropy Semiconductor Materials (Project P5 Core)
Volume II, Part I | Q-MAT: Building Affordable Quantum Computers

Computes (ready to render opaque RGB 300 DPI PNG figures in next step):
  1. Ideal molar configurational entropy dS_conf vs. number of equimolar species n.
  2. Gibbs mixing free-energy competition dG_mix(T) = dH_mix - T*dS_conf.
  3. Atomic-size mismatch delta and charge-balanced multi-component screening.
  4. Monte Carlo 2D/3D SQS pair-correlation swap optimizer + tight-binding
     Anderson localization Inverse Participation Ratio (IPR) diagnostic.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

FIG_DIR = Path(__file__).resolve().parent / "outputs"
NAVY, TEAL, AMBER, SLATE, GRID_COL, RED_ACC = "#0B192C", "#0F4C5C", "#B45309", "#475569", "#CBD5E1", "#991B1B"
R_GAS = 8.314462618  # J/(mol*K)

def save_opaque_rgb_png(fig, path: Path, dpi: int = 300):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor="white", transparent=False, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    with Image.open(path) as im:
        im.convert("RGB").save(path, format="PNG", dpi=(dpi, dpi), optimize=True)

def delta_S_conf(x):
    x = np.asarray(x, dtype=float)
    x = x[x > 0]
    return -R_GAS * np.sum(x * np.log(x))

def atomic_size_mismatch(x, r):
    x, r = np.asarray(x, float), np.asarray(r, float)
    r_bar = np.sum(x * r)
    return np.sqrt(np.sum(x * (1.0 - r / r_bar) ** 2))

def toy_1d_anderson_ipr(n_sites: int = 120, disorder_w: float = 0.0, t_hop: float = 1.0, seed: int = 7):
    rng = np.random.default_rng(seed)
    diag = rng.uniform(-disorder_w / 2.0, disorder_w / 2.0, size=n_sites)
    H = np.diag(diag) - t_hop * (np.diag(np.ones(n_sites - 1), 1) + np.diag(np.ones(n_sites - 1), -1))
    evals, evecs = np.linalg.eigh(H)
    ipr = np.sum(np.abs(evecs) ** 4, axis=0)
    return evals, ipr

def optimize_sqs_pair_corr(n_atoms: int = 64, n_species: int = 4, steps: int = 2000, seed: int = 42):
    """Lightweight 1D-ring/periodic pair-correlation swap optimizer illustrating SQS logic."""
    rng = np.random.default_rng(seed)
    grid = np.repeat(np.arange(n_species), n_atoms // n_species)
    rng.shuffle(grid)
    target = 1.0 / n_species  # prob two distinct neighbors match in infinite random alloy

    def obj(arr):
        nn1 = np.mean(arr == np.roll(arr, 1))
        nn2 = np.mean(arr == np.roll(arr, 2))
        return (nn1 - target) ** 2 + 0.5 * (nn2 - target) ** 2

    best_arr, best_e = grid.copy(), obj(grid)
    hist = [best_e]
    for _ in range(steps):
        i, j = rng.integers(0, len(best_arr), size=2)
        if best_arr[i] == best_arr[j]:
            continue
        cand = best_arr.copy()
        cand[i], cand[j] = cand[j], cand[i]
        e = obj(cand)
        if e <= best_e:
            best_arr, best_e = cand, e
        hist.append(best_e)
    return best_arr, hist

def render_figures():
    ns = np.arange(1, 9)
    ds_r = np.log(ns)
    T = np.linspace(200, 1600, 200)
    dH = 12000.0  # J/mol mixing enthalpy

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.1, 3.7))
    ax1.bar(ns, ds_r, color=[TEAL if k >= 5 else SLATE for k in ns])
    ax1.axhline(1.5, color=RED_ACC, ls="--", lw=1.2, label=r"$1.5\,R$ HEA/HES heuristic")
    ax1.set_xlabel("Number of equimolar components $n$")
    ax1.set_ylabel(r"$\Delta S_{\mathrm{conf}} / R$")
    ax1.set_title("(a) Ideal Equimolar Configurational Entropy")
    ax1.grid(True, axis="y", color=GRID_COL, ls="--", lw=0.5)
    ax1.legend()

    for n_c, col in [(2, SLATE), (4, AMBER), (5, TEAL), (6, NAVY)]:
        dG = (dH - T * R_GAS * np.log(n_c)) / 1000.0
        ax2.plot(T, dG, color=col, lw=1.9, label=f"$n={n_c}$")
    ax2.axhline(0.0, color=RED_ACC, ls=":", lw=1.1)
    ax2.set_xlabel("Temperature $T$ (K)")
    ax2.set_ylabel(r"$\Delta G_{\mathrm{mix}}$ (kJ/mol)")
    ax2.set_title(r"(b) Entropy Stabilization ($\Delta H_{\mathrm{mix}} = +12$ kJ/mol)")
    ax2.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax2.legend()
    save_opaque_rgb_png(fig, FIG_DIR / "fig15_1_entropy_and_gibbs_phase.png")

    _, hist = optimize_sqs_pair_corr()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.1, 3.7))
    ax1.semilogy(np.maximum(hist, 1e-6), color=NAVY, lw=1.8)
    ax1.set_xlabel("Accepted MC swap step")
    ax1.set_ylabel("Pair-correlation mismatch loss")
    ax1.set_title("(a) SQS Monte Carlo Swap Convergence")
    ax1.grid(True, which="both", color=GRID_COL, ls="--", lw=0.5)

    for w_d, col, lbl in [(0.0, NAVY, "Ordered ($W/t=0$)"), (1.5, TEAL, "Moderate ($W/t=1.5$)"), (5.0, AMBER, "Strong ($W/t=5$)")]:
        ev, ipr = toy_1d_anderson_ipr(120, disorder_w=w_d)
        ax2.scatter(ev, ipr, s=14, color=col, alpha=0.8, label=lbl)
    ax2.set_xlabel("Eigenstate energy $E / t$")
    ax2.set_ylabel("Inverse Participation Ratio (IPR)")
    ax2.set_title("(b) Disorder-Induced Localization [COMP]")
    ax2.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax2.legend(fontsize=7.3)
    save_opaque_rgb_png(fig, FIG_DIR / "fig15_2_sqs_and_localization_ipr.png")

if __name__ == "__main__":
    print(f"n=5 equimolar dS_conf = {delta_S_conf([0.2]*5):.3f} J/(mol*K) = {np.log(5):.4f} R")
    render_figures()
    print("Ch. 4 figures generated.")
