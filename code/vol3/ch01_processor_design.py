"""Volume III, Ch. 1 — Quantum Processor Design (Rent's Rule Wiring & FDM Spacing)."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

FIG_DIR = Path(__file__).resolve().parent / "outputs"
NAVY, TEAL, AMBER, SLATE, GRID_COL, RED_ACC = "#0B192C", "#0F4C5C", "#B45309", "#475569", "#CBD5E1", "#991B1B"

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
    nq = np.logspace(0, 4, 200)
    io_direct = 4.0 * nq           # direct 1-to-1 fan-out (~4 gates/lines per qubit)
    io_mux = 4.0 * (nq ** 0.5)     # Rent exponent p=0.5 crossbar/2D mux
    io_heavy = 4.0 * (nq ** 0.65)  # intermediate routing overhead

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8))
    fig.subplots_adjust(wspace=0.30)
    ax1.loglog(nq, io_direct, color=RED_ACC, lw=2.0, label="Direct fan-out ($p=1.0$)")
    ax1.loglog(nq, io_heavy, color=AMBER, lw=1.9, ls="--", label="Partial mux ($p=0.65$)")
    ax1.loglog(nq, io_mux, color=TEAL, lw=2.1, label="Crossbar / 2D ($p=0.50$)")
    ax1.scatter([8, 64, 1000], [32, 256, 4000], color=RED_ACC, s=28, zorder=5)
    ax1.set_xlabel("Physical qubit count $N_q$")
    ax1.set_ylabel("Required control/readout lines $N_{\\mathrm{IO}}$")
    ax1.set_title("(a) Rent-Rule Wiring Scaling ($N_{\\mathrm{IO}} = 4N_q^p$)")
    ax1.grid(True, which="both", color=GRID_COL, ls="--", lw=0.45)
    ax1.legend(fontsize=7.3)

    # Panel (b): Illustrative nearest-neighbor collision count vs readout bandwidth / qubit spacing
    k_mux = np.arange(1, 17)
    bw_per_ch_MHz = 2000.0 / k_mux  # 2 GHz total feedline BW shared by k resonators
    ax2.plot(k_mux, bw_per_ch_MHz, "o-", color=NAVY, lw=2.0, ms=5)
    ax2.axhline(100.0, color=AMBER, ls="--", lw=1.2, label="100 MHz min spacing target")
    ax2.set_xlabel("Multiplexed qubits per feedline ($k$)")
    ax2.set_ylabel("Channel spacing $\\Delta f$ (MHz)")
    ax2.set_title("(b) FDM Feedline Allocation (2 GHz BW)")
    ax2.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax2.legend(fontsize=7.3)
    save_rgb(fig, "fig1_1_rent_wiring_and_fdm.png")
    print(f"N_q=1000: direct={4000}, p=0.5={4*1000**0.5:.1f} lines")
