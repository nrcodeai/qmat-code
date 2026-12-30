"""Deterministic SHA-256 hashing for DFT/MD provenance caching."""
import hashlib
import json
from typing import Any, Mapping


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_dft_cache_key(
    structure_canonical: Mapping[str, Any],
    input_deck_text: str,
    pseudopotential_sha256: str,
) -> str:
    """Return a deterministic SHA-256 cache key preventing stale HPC hits."""
    payload = {
        "structure": structure_canonical,
        "input_deck": input_deck_text.strip(),
        "pseudo_sha256": pseudopotential_sha256.lower().strip(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(encoded)
