"""Unit tests for Q-MAT Discovery Engine MVP (Vol. II, Ch. 12)."""
import sqlite3
import pytest

from qmat_engine.db import init_sqlite_db
from qmat_engine.etl_seed import seed_database
from qmat_engine.hashing import compute_dft_cache_key
from qmat_engine.qe_runner import prepare_qe_job
from qmat_engine.ranker import Candidate, is_cmos_allowed, pareto_non_dominated


def test_deterministic_sha256_cache_key():
    struct = {"formula": "Si", "a_ang": 5.4310, "coords": [[0, 0, 0], [0.25, 0.25, 0.25]]}
    k1 = compute_dft_cache_key(struct, "ecutwfc = 40.0", "abc123")
    k2 = compute_dft_cache_key(struct, "ecutwfc = 40.0", "ABC123")
    k3 = compute_dft_cache_key(struct, "ecutwfc = 50.0", "abc123")
    assert k1 == k2
    assert k1 != k3
    assert len(k1) == 64


def test_pareto_and_cmos_ban_filter():
    cands = [
        Candidate("A_si", ["Si", "O"], [0.01, 0.20]),
        Candidate("B_dom", ["Si", "N"], [0.05, 0.40]),
        Candidate("C_au", ["Au", "Si"], [0.00, 0.01]),  # banned FEOL contaminant!
        Candidate("D_trade", ["Al", "N"], [0.03, 0.10]),
    ]
    assert not is_cmos_allowed(["Au", "Si"])
    front = pareto_non_dominated(cands, enforce_cmos=True)
    ids = {c.material_id for c in front}
    assert ids == {"A_si", "D_trade"}


def test_db_enforces_epistemic_segregation():
    conn = init_sqlite_db(":memory:")
    conn.execute(
        "INSERT INTO materials(reduced_formula, composition_hash) VALUES ('Si', 'hash_si')"
    )
    conn.execute(
        "INSERT INTO ml_models(name, dataset_sha256, split_strategy) VALUES ('rf_v1', 'deadbeef', 'group')"
    )
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO predictions(material_id, model_id, tag, target_name, mean_value, epistemic_std) "
            "VALUES (1, 1, 'EXP', 'bandgap_ev', 1.12, 0.05)"
        )
    conn.execute(
        "INSERT INTO predictions(material_id, model_id, tag, target_name, mean_value, epistemic_std) "
        "VALUES (1, 1, 'COMP', 'bandgap_ev', 1.12, 0.05)"
    )
    conn.commit()
    conn.close()


def test_etl_seed_flags_cmos_ban():
    conn = seed_database(":memory:")
    total = conn.execute("SELECT COUNT(*) FROM materials").fetchone()[0]
    banned = conn.execute("SELECT reduced_formula FROM materials WHERE cmos_banned = 1").fetchall()
    assert total == 8
    assert [r["reduced_formula"] for r in banned] == ["AuSi"]
    conn.close()


def test_qe_runner_prepares_hashed_dry_run():
    job = prepare_qe_job({"formula": "Si", "a_ang": 5.4310}, ecutwfc_ry=45.0, kmesh=(8, 8, 8))
    assert job["tag"] == "COMP"
    assert job["mode"] == "dry_run_mvp"
    assert job["kmesh"] == "8x8x8"
    assert len(job["cache_key"]) == 64
