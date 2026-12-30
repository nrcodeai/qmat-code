"""Volume III, Ch. 5 — Quantum Packaging & Interconnects (Box Modes & Wire-Bond Reactance)."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

FIG_DIR = Path(__file__).resolve().parent / "outputs"
NAVY, TEAL, AMBER, SLATE, GRID_COL, RED_ACC = "#0B192C", "#0F4C5C", "#B45309", "#475569", "#CBD5E1", "#991B1B"
C_LIGHT = 299792458.0
MU_0 = 1.25663706212e-6

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.6, "axes.titlesize": 9.6,
                     "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False})

def save_rgb(fig, name: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p = FIG_DIR / name
    fig.savefig(p, dpi=300, facecolor="white", transparent=False, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    with Image.open(p) as im:
        im.convert("RGB").save(p, format="PNG", dpi=(300, 300), optimize=True)

def wirebond_L_nH(length_mm: float, radius_um: float = 12.5) -> float:
    l_m = length_mm * 1e-3
    r_m = radius_um * 1e-6
    return (MU_0 * l_m / (2.0 * np.pi)) * (np.log(2.0 * l_m / r_m) - 1.0) * 1e9

if __name__ == "__main__":
    a_mm = np.linspace(5.0, 25.0, 200)
    f101_vac = (C_LIGHT / (2.0 * np.sqrt(1.0))) * np.sqrt(2.0) / (a_mm * 1e-3) * 1e-9  # GHz (square cavity a=b)
    f101_si = f101_vac / np.sqrt(11.7)

    freqs = np.linspace(0.5, 12.0, 200)
    L_2mm = wirebond_L_nH(2.0)
    L_05mm = wirebond_L_nH(0.5)
    L_bump = 0.05  # illustrative 50 pH flip-chip In bump

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8))
    fig.subplots_adjust(wspace=0.30)
    ax1.plot(a_mm, f101_vac, color=NAVY, lw=2.1, label="Vacuum cavity ($\\varepsilon_r=1$)")
    ax1.plot(a_mm, f101_si, color=TEAL, lw=2.0, ls="--", label="Si-filled ($\\varepsilon_r=11.7$)")
    ax1.axhline(15.0, color=AMBER, ls=":", lw=1.2, label="15 GHz safe target")
    ax1.set_xlabel("Square package cavity width $a = b$ (mm)")
    ax1.set_ylabel("Lowest TE$_{101}$ box mode $f_{101}$ (GHz)")
    ax1.set_title("(a) Package Cavity Box-Mode Frequency")
    ax1.set_ylim(0, 45)
    ax1.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax1.legend(fontsize=7.2)

    ax2.plot(freqs, 2 * np.pi * freqs * L_2mm, color=RED_ACC, lw=2.0, label=f"2.0 mm bond ({L_2mm:.2f} nH)")
    ax2.plot(freqs, 2 * np.pi * freqs * L_05mm, color=AMBER, lw=2.0, ls="--", label=f"0.5 mm bond ({L_05mm:.2f} nH)")
    ax2.plot(freqs, 2 * np.pi * freqs * L_bump, color=TEAL, lw=2.1, label="Flip-chip In bump (~0.05 nH)")
    ax2.axhline(50.0, color=NAVY, ls=":", lw=1.1, label="$Z_0 = 50\\ \\Omega$ ref.")
    ax2.set_xlabel("Signal frequency $f$ (GHz)")
    ax2.set_ylabel("Parasitic reactance $X_L = 2\\pi f L$ ($\\Omega$)")
    ax2.set_title("(b) Interconnect Parasitic Reactance")
    ax2.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax2.legend(fontsize=7.1)
    save_rgb(fig, "fig5_1_box_mode_and_wirebond.png")
    print(f"L(2.0mm)={L_2mm:.3f} nH (X@6GHz={2*np.pi*6*L_2mm:.1f} ohm) | L(0.5mm)={L_05mm:.3f} nH")
    print(f"f101(15mm vac)={C_LIGHT/2*np.sqrt(2)/0.015*1e-9:.2f} GHz")
