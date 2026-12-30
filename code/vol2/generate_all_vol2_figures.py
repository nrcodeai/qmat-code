"""
Run this script in the next chat to generate ALL remaining Volume II figures
(Vol. II, Ch. 3–12) as strictly opaque RGB 300 DPI PNGs inside content/figures/.
"""
import subprocess
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
SCRIPTS = [
    "ch03_compound_alloys.py",
    "ch04_high_entropy_semiconductors.py",
    "ch05_2d_materials.py",
    "ch06_superconducting_photonic.py",
    "ch07_dielectric_interface.py",
    "ch08_materials_screening_funnel.py",
    "ch09_dft_md_workflows.py",
    "ch10_ml_materials_discovery.py",
    "ch11_generative_bo_design.py",
    "ch12_engine_diagram.py",
]

if __name__ == "__main__":
    for name in SCRIPTS:
        print(f"\n>>> Running {name} ...")
        res = subprocess.run([sys.executable, str(CODE_DIR / name)], check=True)
    print("\nALL Volume II Ch. 3-12 figures generated cleanly!")
