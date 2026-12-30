"""Volume III, Ch. 3 — Cryogenic Systems (Project P12 Part 1: DR Cooling & Thermal Load)."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

FIG_DIR = Path(__file__).resolve().parent / "outputs"
NAVY, TEAL, AMBER, SLATE, GRID_COL, RED_ACC = "#0B192C", "#0F4C5C", "#B45309", "#475569", "#CBD5E1", "#991B1B"
H = 6.62607015e-34
KB = 1.380649e-23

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
    T = np.logspace(-2, 0.7, 250)  # 10 mK to 5 K
    f_ghz = 5.0
    n_th = 1.0 / (np.exp((H * f_ghz * 1e9) / (KB * T)) - 1.0)

    T_mc = np.linspace(0.010, 0.150, 200)  # 10 mK to 150 mK
    q_100 = 84.0 * 100e-6 * (T_mc ** 2) * 1e6  # uW (n3 = 100 umol/s)
    q_300 = 84.0 * 300e-6 * (T_mc ** 2) * 1e6  # uW (n3 = 300 umol/s)
    q_1000 = 84.0 * 1000e-6 * (T_mc ** 2) * 1e6  # uW (n3 = 1 mmol/s)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8))
    fig.subplots_adjust(wspace=0.30)
    ax1.loglog(T * 1e3, np.maximum(n_th, 1e-12), color=NAVY, lw=2.1, label="5.0 GHz qubit mode")
    ax1.axhline(1e-2, color=TEAL, ls="--", lw=1.1, label="$\\bar{n}_{\\mathrm{th}} = 10^{-2}$ threshold")
    ax1.axvline(20.0, color=AMBER, ls=":", lw=1.1, label="20 mK MXC")
    ax1.set_xlabel("Temperature $T$ (mK)")
    ax1.set_ylabel("Thermal photon occupation $\\bar{n}_{\\mathrm{th}}$")
    ax1.set_title("(a) Bose–Einstein Occupation (5 GHz)")
    ax1.set_ylim(1e-8, 50)
    ax1.grid(True, which="both", color=GRID_COL, ls="--", lw=0.45)
    ax1.legend(fontsize=7.2)

    ax2.plot(T_mc * 1e3, q_100, color=SLATE, lw=1.9, label="$\\dot{n}_3 = 100\\ \\mu$mol/s")
    ax2.plot(T_mc * 1e3, q_300, color=TEAL, lw=2.0, label="$\\dot{n}_3 = 300\\ \\mu$mol/s")
    ax2.plot(T_mc * 1e3, q_1000, color=NAVY, lw=2.1, label="$\\dot{n}_3 = 1.0$ mmol/s")
    ax2.set_xlabel("Mixing-chamber temperature $T_{\\mathrm{MC}}$ (mK)")
    ax2.set_ylabel("Cooling power $\\dot{Q}_{\\mathrm{MC}}$ ($\\mu$W)")
    ax2.set_title("(b) DR Cooling Power ($84\\,\\dot{n}_3 T_{\\mathrm{MC}}^2$)")
    ax2.set_yscale("log")
    ax2.set_ylim(1, 2.5e3)
    ax2.grid(True, which="both", color=GRID_COL, ls="--", lw=0.45)
    ax2.legend(fontsize=7.2)
    save_rgb(fig, "fig3_1_dr_thermal_and_bose.png")
    print(f"n_th(5 GHz, 20 mK)={1/(np.exp(H*5e9/(KB*0.02))-1):.2e} | n_th(5 GHz, 1 K)={1/(np.exp(H*5e9/(KB*1.0))-1):.2f}")
    print(f"Q_MC(300 umol/s, 100 mK)={84*300e-6*0.1**2*1e6:.1f} uW | (20 mK)={84*300e-6*0.02**2*1e6:.2f} uW")
