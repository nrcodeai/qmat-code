"""Volume III, Ch. 4 — Cryogenic CMOS & Quantum Control Electronics (Project P12 Part 2)."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

FIG_DIR = Path(__file__).resolve().parent / "outputs"
NAVY, TEAL, AMBER, SLATE, GRID_COL, RED_ACC = "#0B192C", "#0F4C5C", "#B45309", "#475569", "#CBD5E1", "#991B1B"
KB = 1.380649e-23
E_CHG = 1.602176634e-19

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
    T = np.linspace(4.0, 300.0, 200)
    ss_ideal = np.log(10.0) * (KB * T / E_CHG) * 1e3  # mV/dec
    # Empirical band-tail/interface-trap saturation model (~10-15 mV/dec floor below ~40 K)
    ss_sat = np.sqrt((1.05 * ss_ideal) ** 2 + 12.0 ** 2)

    nq = np.logspace(1, 4, 200)
    p_4k = (1.5 / nq) * 1e3      # mW/qubit for 1.5 W @ 4 K stage
    p_100mk = (0.010 / nq) * 1e3 # mW/qubit for 10 mW @ 100 mK stage
    p_20mk = (0.0005 / nq) * 1e3 # mW/qubit for 0.5 mW @ 20 mK stage

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8))
    fig.subplots_adjust(wspace=0.30)
    ax1.plot(T, ss_ideal, color=SLATE, ls="--", lw=1.7, label="Ideal Boltzmann ($n=1$)")
    ax1.plot(T, ss_sat, color=NAVY, lw=2.2, label="Band-tail saturated [COMP]")
    ax1.axvline(40.0, color=AMBER, ls=":", lw=1.1, label="Saturation onset (~40 K)")
    ax1.set_xlabel("Temperature $T$ (K)")
    ax1.set_ylabel("Subthreshold swing $SS$ (mV/dec)")
    ax1.set_title("(a) Cryo-MOSFET Subthreshold Swing")
    ax1.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax1.legend(fontsize=7.2)

    ax2.loglog(nq, p_4k, color=NAVY, lw=2.1, label="4 K stage (1.5 W budget)")
    ax2.loglog(nq, p_100mk, color=TEAL, lw=2.0, ls="--", label="100 mK stage (10 mW)")
    ax2.loglog(nq, p_20mk, color=RED_ACC, lw=1.8, ls="-.", label="20 mK MXC (0.5 mW)")
    ax2.set_xlabel("Number of qubits $N_q$")
    ax2.set_ylabel("Max allowable power/qubit (mW)")
    ax2.set_title("(b) Cryogenic Control Power Ceiling")
    ax2.grid(True, which="both", color=GRID_COL, ls="--", lw=0.45)
    ax2.legend(fontsize=7.1)
    save_rgb(fig, "fig4_1_cryo_cmos_power_and_ss.png")
    print(f"SS ideal(300 K)={np.log(10)*KB*300/E_CHG*1e3:.2f} mV/dec | (4 K)={np.log(10)*KB*4/E_CHG*1e3:.2f} mV/dec")
    print(f"1000 qubits @ 4K (1.5 W) = {1.5/1000*1e3:.2f} mW/q | @ 100 mK (10 mW) = {0.01/1000*1e6:.1f} uW/q")
