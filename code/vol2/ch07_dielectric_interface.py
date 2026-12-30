"""
Chapter 7 — Dielectric and Interface Engineering
Volume II, Part I | Q-MAT: Building Affordable Quantum Computers

Computes (ready to render opaque RGB 300 DPI PNG figures in next step):
  1. Ensemble of 50 log-uniform random telegraph fluctuators (RTFs) reproducing
     classic 1/f charge-noise PSD S_V(f) with fitted spectral slope alpha.
  2. Deal-Grove thermal oxidation thickness x_0(t) curves (dry SiO2 at 900/1000/1100 C
     using illustrative textbook parameters clearly labeled) and EOT scaling.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

FIG_DIR = Path(__file__).resolve().parent / "outputs"
NAVY, TEAL, AMBER, SLATE, GRID_COL, RED_ACC = "#0B192C", "#0F4C5C", "#B45309", "#475569", "#CBD5E1", "#991B1B"

def save_opaque_rgb_png(fig, path: Path, dpi: int = 300):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor="white", transparent=False, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    with Image.open(path) as im:
        im.convert("RGB").save(path, format="PNG", dpi=(dpi, dpi), optimize=True)

def rtf_ensemble_psd(freqs, n_traps: int = 50, tau_min: float = 1e-4, tau_max: float = 1e3, seed: int = 12):
    rng = np.random.default_rng(seed)
    taus = 10.0 ** rng.uniform(np.log10(tau_min), np.log10(tau_max), size=n_traps)
    amps = rng.normal(1.0, 0.12, size=n_traps) ** 2
    indiv = np.array([4.0 * a * t / (1.0 + (2.0 * np.pi * freqs * t) ** 2) for a, t in zip(amps, taus)])
    return indiv, indiv.sum(axis=0)

def deal_grove_um(t_hr, A_um: float, B_um2_hr: float, tau_hr: float = 0.0):
    return 0.5 * A_um * (np.sqrt(1.0 + (t_hr + tau_hr) / (A_um ** 2 / (4.0 * B_um2_hr))) - 1.0)

def render_figures():
    freqs = np.logspace(-3, 3, 400)
    indiv, total = rtf_ensemble_psd(freqs, n_traps=50)
    mask = (freqs >= 1e-2) & (freqs <= 1e2)
    slope, intercept = np.polyfit(np.log10(freqs[mask]), np.log10(total[mask]), 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.7))
    for k in range(0, len(indiv), 3):
        ax1.loglog(freqs, indiv[k], color=GRID_COL, lw=0.7)
    ax1.loglog(freqs, total, color=NAVY, lw=2.2, label="Sum of 50 RTFs")
    ax1.loglog(freqs[mask], 10 ** (intercept + slope * np.log10(freqs[mask])),
               color=AMBER, ls="--", lw=1.6, label=f"Fit: $1/f^{{{-slope:.2f}}}$")
    ax1.set_xlabel("Frequency $f$ (Hz)")
    ax1.set_ylabel("Normalized PSD $S_V(f)$ (a.u.)")
    ax1.set_title("(a) McWhorter Ensemble: RTFs → $1/f$ Noise")
    ax1.set_ylim(1e-4, 1e4)
    ax1.grid(True, which="both", color=GRID_COL, ls="--", lw=0.45)
    ax1.legend(fontsize=7.4)

    # Panel (b): Illustrative dry-O2 Deal-Grove oxidation curves
    t_hr = np.linspace(0, 6.0, 200)
    # Standard dry-O2 Deal-Grove regime illustration (um, hr)
    ax2.plot(t_hr, deal_grove_um(t_hr, 0.235, 0.005) * 1000, color=TEAL, lw=1.9, label="900 °C dry (illustrative)")
    ax2.plot(t_hr, deal_grove_um(t_hr, 0.165, 0.0117) * 1000, color=NAVY, lw=1.9, label="1000 °C dry (illustrative)")
    ax2.plot(t_hr, deal_grove_um(t_hr, 0.090, 0.027) * 1000, color=AMBER, lw=1.9, label="1100 °C dry (illustrative)")
    ax2.set_xlabel("Oxidation time $t$ (hours)")
    ax2.set_ylabel("Oxide thickness $x_0$ (nm)")
    ax2.set_title("(b) Deal–Grove Thermal Oxidation Kinetics")
    ax2.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax2.legend(fontsize=7.2)
    save_opaque_rgb_png(fig, FIG_DIR / "fig18_1_rtf_to_1f_noise.png")

    t_hk = np.linspace(1.0, 12.0, 150)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for name, er, col in [("SiO₂ (εᵣ=3.9)", 3.9, SLATE), ("Si₃N₄ (εᵣ=7.2)", 7.2, TEAL),
                          ("Al₂O₃ (εᵣ=8.5)", 8.5, NAVY), ("HfO₂ (εᵣ=22)", 22.0, AMBER)]:
        ax.plot(t_hk, t_hk * (3.9 / er), color=col, lw=2.0, label=name)
    ax.set_xlabel("Physical dielectric thickness $t_{\\mathrm{hk}}$ (nm)")
    ax.set_ylabel("Equivalent Oxide Thickness EOT (nm)")
    ax.set_title("EOT Scaling Across Gate & Passivation Dielectrics")
    ax.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax.legend()
    save_opaque_rgb_png(fig, FIG_DIR / "fig18_2_deal_grove_and_eot.png")

if __name__ == "__main__":
    print(f"5 nm HfO2 (er=20) EOT = {5.0 * 3.9 / 20.0:.3f} nm")
    render_figures()
    print("Ch. 7 figures generated.")
