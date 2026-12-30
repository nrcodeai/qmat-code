"""Volume III, Ch. 8 — Material Characterization Lab (XRD Bragg Shift & Scherrer Broadening)."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

FIG_DIR = Path(__file__).resolve().parent / "outputs"
NAVY, TEAL, AMBER, SLATE, GRID_COL = "#0B192C", "#0F4C5C", "#B45309", "#475569", "#CBD5E1"
LAM_CU_KA = 1.5406  # Angstroms (Cu K-alpha1)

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
    # Si(004) reflection: d_004 = a/4
    a_si = 5.4310
    d_si = a_si / 4.0
    th2_si = 2.0 * np.degrees(np.arcsin(LAM_CU_KA / (2.0 * d_si)))
    a_sige = 5.4934  # relaxed Si0.7Ge0.3
    th2_sige = 2.0 * np.degrees(np.arcsin(LAM_CU_KA / (2.0 * (a_sige / 4.0))))

    x2t = np.linspace(67.2, 70.0, 400)
    p_si = np.exp(-0.5 * ((x2t - th2_si) / 0.04) ** 2)
    p_sige = 0.65 * np.exp(-0.5 * ((x2t - th2_sige) / 0.09) ** 2)

    # Scherrer grain size vs FWHM beta (deg), K=0.9
    beta_deg = np.linspace(0.08, 1.5, 200)
    D_nm = (0.9 * (LAM_CU_KA * 0.1)) / (np.radians(beta_deg) * np.cos(np.radians(th2_si / 2.0)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8))
    fig.subplots_adjust(wspace=0.30)
    ax1.plot(x2t, p_si, color=NAVY, lw=2.0, label=f"Si(004) ($2\\theta={th2_si:.2f}^\\circ$)")
    ax1.plot(x2t, p_sige, color=AMBER, lw=2.0, ls="--", label=f"Relaxed Si$_{{0.7}}$Ge$_{{0.3}}$ ($2\\theta={th2_sige:.2f}^\\circ$)")
    ax1.set_xlabel(r"Diffraction angle $2\theta$ (deg, Cu $K\alpha_1$)")
    ax1.set_ylabel("Normalized intensity (a.u.)")
    ax1.set_title("(a) Synthetic XRD (004) Strain Shift [COMP]")
    ax1.grid(True, color=GRID_COL, ls="--", lw=0.5)
    ax1.legend(fontsize=7.2)

    ax2.loglog(beta_deg, D_nm, color=TEAL, lw=2.1)
    ax2.set_xlabel(r"Peak FWHM $\beta$ (degrees)")
    ax2.set_ylabel("Crystallite size $D$ (nm)")
    ax2.set_title("(b) Scherrer Broadening ($K=0.9$, Si 004)")
    ax2.grid(True, which="both", color=GRID_COL, ls="--", lw=0.45)
    save_rgb(fig, "fig8_1_xrd_bragg_and_scherrer.png")
    print(f"Cu Ka1 Si(004) 2theta = {th2_si:.3f} deg | Si0.7Ge0.3(004) = {th2_sige:.3f} deg")
