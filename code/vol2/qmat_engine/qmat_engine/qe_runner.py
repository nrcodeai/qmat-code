"""Cache-aware Quantum ESPRESSO (pw.x) runner wrapper (dry-run safe for local MVP)."""
from typing import Any, Mapping
from .hashing import compute_dft_cache_key


def prepare_qe_job(
    structure_canonical: Mapping[str, Any],
    ecutwfc_ry: float = 40.0,
    kmesh: tuple[int, int, int] = (6, 6, 6),
    pseudo_filename: str = "Si.pbe-n-rrkjus_psl.1.0.0.UPF",
    pseudo_sha256: str = "tbd_placeholder_sha256",
) -> dict[str, Any]:
    kx, ky, kz = kmesh
    deck = (
        f"&CONTROL\n  calculation = 'scf'\n  prefix = 'qmat_run'\n/\n"
        f"&SYSTEM\n  ecutwfc = {ecutwfc_ry:.1f}\n  ecutrho = {ecutwfc_ry * 8.0:.1f}\n/\n"
        f"ATOMIC_SPECIES\n  {pseudo_filename}\n"
        f"K_POINTS automatic\n  {kx} {ky} {kz} 0 0 0\n"
    )
    cache_key = compute_dft_cache_key(structure_canonical, deck, pseudo_sha256)
    return {
        "input_deck": deck,
        "cache_key": cache_key,
        "ecutwfc_ry": ecutwfc_ry,
        "kmesh": f"{kx}x{ky}x{kz}",
        "mode": "dry_run_mvp",
        "tag": "COMP",
    }
