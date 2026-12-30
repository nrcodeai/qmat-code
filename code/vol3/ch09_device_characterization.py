"""Volume III, Ch. 9 — Quantum Device Characterization (Ramsey T2* & Clifford RB Fit)."""
from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit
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

if __name__ == "__main__":
    rng = np.random.default_rng(101)
    # 1. Synthetic Ramsey dataset (Gaussian quasistatic envelope, T2* = 12 us, detuning = 0.25 MHz)
    t_us = np.linspace(0, 30, 80)
    ramsey_fn = lambda t, T2s, df, phi: 0.5 * (1.0 + np.exp(-((t / T2s) ** 2)) * np.cos(2 * np.pi * df * t + phi))
    y_ram = np.clip(ramsey_fn(t_us, 12.0, 0.25, 0.1) + rng.normal(0, 0.03, len(t_us)), 0, 1)
    popt_r, _ = curve_fit(ramsey_fn, t_us, y_ram, p0=[10.0, 0.24, 0.0])

    # 2. Synthetic 1Q Clifford Randomized Benchmarking (d=2 -> r = (1-p)/2)
    m_seq = np.array([1, 5, 10, 20, 40, 80, 120, 180, 260, 360], dtype=float)
    rb_fn = lambda m, A, p, B: A * (p ** m) + B
    y_rb = np.clip(rb_fn(m_seq, 0.48, 0.9965, 0.50) + rng.normal(0, 0.008, len(m_seq)), 0.45, 1.0)
    popt_rb, _ = curve_fit(rb_fn, m_seq, y_rb, p0=[0.48, 0.995, 0.50])
    r_cliff = (1.0 - popt_rb[1]) / 2.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8))
    fig.subplots_adjust(wspace=0.30)
    t_fine = np.linspace(0, 30, 300)
    ax1.scatter(t_us, y_ram, s=18, color=TEAL, alpha=0.85, label="Simulated data [COMP]")
    ax1.plot(t_fine, ramsey_fn(t_fine, *popt_r), color=NAVY, lw=1.9, label=f"Fit: $T_2^*={popt_r[0]:.2f}\\ \\mu$s")
    ax1.set_xlabel("Wait time $\\tau$ ($\\mu$s)")
    ax1.set_ylabel("Excited probability $P(|1\\rangle)$")
    ax1.set_title("(a) Ramsey Free-Induction Decay")
    ax1.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax1.legend(fontsize=7.3)

    m_fine = np.linspace(1, 360, 200)
    ax2.scatter(m_seq, y_rb, s=30, color=AMBER, zorder=5, label="Simulated RB [COMP]")
    ax2.plot(m_fine, rb_fn(m_fine, *popt_rb), color=NAVY, lw=2.0,
             label=f"Fit: $p={popt_rb[1]:.4f}$ ($r_C={r_cliff*100:.3f}\\%$)")
    ax2.set_xlabel("Clifford sequence length $m$")
    ax2.set_ylabel("Survival probability $p(m)$")
    ax2.set_title("(b) Standard 1Q Randomized Benchmarking")
    ax2.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax2.legend(fontsize=7.2)
    save_rgb(fig, "fig9_1_ramsey_and_rb_fit.png")
    print(f"Ramsey fit T2* = {popt_r[0]:.2f} us | RB p = {popt_rb[1]:.5f}, r_C = {r_cliff*100:.4f}%")
