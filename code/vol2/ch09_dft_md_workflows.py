"""
Chapter 9 — Computational Materials Science (Projects P1, P2, P9 Core)
Volume II, Part II | Q-MAT: Building Affordable Quantum Computers

Provides:
  1. Reproducible Quantum ESPRESSO (pw.x) input-deck generator for bulk diamond Si
     with SHA-256 input-hash provenance JSON (no silent parameter drift!).
  2. Lightweight velocity-Verlet classical harmonic/pair-potential Si relaxation demo.
  3. Plotting helpers (run in next chat to emit opaque RGB 300 DPI PNGs) for
     DFT E_cut convergence illustration and charged defect formation energy E^f(E_F).
"""
import hashlib
import json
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

def build_qe_si_scf_input(ecutwfc_ry: float = 40.0, kmesh: int = 6, a_ang: float = 5.4310,
                          pseudo_file: str = "Si.pbe-n-rrkjus_psl.1.0.0.UPF") -> tuple[str, str]:
    """Generate a clean Quantum ESPRESSO pw.x SCF deck + deterministic SHA-256 hash."""
    text = f"""&CONTROL
  calculation = 'scf'
  prefix      = 'si_qmat'
  outdir      = './tmp'
  pseudo_dir  = './pseudo'
  verbosity   = 'high'
/
&SYSTEM
  ibrav     = 2
  celldm(1) = {a_ang * 1.889726125:.6f}
  nat       = 2
  ntyp      = 1
  ecutwfc   = {ecutwfc_ry:.1f}
  ecutrho   = {ecutwfc_ry * 8.0:.1f}
/
&ELECTRONS
  conv_thr = 1.0d-8
/
ATOMIC_SPECIES
  Si  28.085  {pseudo_file}
ATOMIC_POSITIONS crystal
  Si  0.00  0.00  0.00
  Si  0.25  0.25  0.25
K_POINTS automatic
  {kmesh} {kmesh} {kmesh} 0 0 0
"""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return text, digest

def velocity_verlet_step(x, v, a_func, dt):
    a0 = a_func(x)
    x_new = x + v * dt + 0.5 * a0 * dt * dt
    a1 = a_func(x_new)
    v_new = v + 0.5 * (a0 + a1) * dt
    return x_new, v_new

def render_figures():
    # Illustrative synthetic convergence profile demonstrating <1 meV/atom criterion
    ecuts = np.array([20, 25, 30, 35, 40, 50, 60, 70])
    dE_meV = np.array([48.0, 18.0, 6.2, 2.4, 0.75, 0.18, 0.04, 0.0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.7))
    ax1.semilogy(ecuts, np.maximum(dE_meV, 0.02), "o-", color=NAVY, lw=2.0)
    ax1.axhline(1.0, color=AMBER, ls="--", lw=1.2, label="1 meV/atom threshold")
    ax1.set_xlabel("Plane-wave cutoff $E_{\\mathrm{cut}}$ (Ry)")
    ax1.set_ylabel(r"$|E - E_{\mathrm{ref}}|$ (meV/atom, illustrative)")
    ax1.set_title("(a) DFT Cutoff Convergence Criterion [COMP]")
    ax1.grid(True, which="both", color=GRID_COL, ls="--", lw=0.5)
    ax1.legend()

    ef = np.linspace(0, 1.12, 100)
    # Illustrative defect formation slopes E^f(E_F) = E0 + q*E_F (demonstrating charge transitions)
    e_plus = 1.6 + 1.0 * ef
    e_neut = 2.1 + 0.0 * ef
    e_minus = 2.8 - 1.0 * ef
    ax2.plot(ef, e_plus, color=TEAL, ls="--", lw=1.4, label="$q = +1$")
    ax2.plot(ef, e_neut, color=SLATE, ls="--", lw=1.4, label="$q = 0$")
    ax2.plot(ef, e_minus, color=AMBER, ls="--", lw=1.4, label="$q = -1$")
    ax2.plot(ef, np.minimum.reduce([e_plus, e_neut, e_minus]), color=NAVY, lw=2.4, label="Lowest-energy state")
    ax2.set_xlabel(r"Fermi level $E_F - E_V$ (eV)")
    ax2.set_ylabel(r"Formation energy $E^f[X^q]$ (eV, illustrative)")
    ax2.set_title("(b) Charged Defect Transition Levels [COMP]")
    ax2.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax2.legend(fontsize=7.3)
    save_opaque_rgb_png(fig, FIG_DIR / "fig20_1_dft_convergence_and_bands.png")

    # Panel Fig 20.2: Velocity-Verlet energy conservation check
    dt = 0.05
    steps = 400
    x, v = 1.0, 0.0
    xs, es = [], []
    a_fn = lambda r: -r
    for _ in range(steps):
        xs.append(x)
        es.append(0.5 * v * v + 0.5 * x * x)
        x, v = velocity_verlet_step(x, v, a_fn, dt)
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    ax.plot(np.arange(steps) * dt, np.array(es) - 0.5, color=TEAL, lw=1.8)
    ax.set_xlabel("Dimensionless time $t$")
    ax.set_ylabel(r"Total energy drift $\Delta E(t)$")
    ax.set_title("Symplectic Velocity-Verlet Energy Stability Check")
    ax.grid(True, color=GRID_COL, ls="--", lw=0.5)
    save_opaque_rgb_png(fig, FIG_DIR / "fig20_2_defect_formation_and_md.png")

if __name__ == "__main__":
    deck, sha = build_qe_si_scf_input()
    print(json.dumps({"calculation": "si_scf_template", "sha256": sha, "tag": "[COMP]"}, indent=2))
    render_figures()
    print("Ch. 9 figures generated.")
