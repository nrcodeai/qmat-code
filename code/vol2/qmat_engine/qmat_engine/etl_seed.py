"""Seed ETL loader populating Q-MAT Discovery Engine SQLite DB with verified reference rows."""
import sqlite3
from pathlib import Path
from .db import init_sqlite_db
from .hashing import sha256_bytes
from .ranker import is_cmos_allowed

SEED_MATERIALS = [
    ("Si", ["Si"], 0.9532),
    ("SiO2", ["Si", "O"], 0.9840),
    ("Si3N4", ["Si", "N"], 0.4081),
    ("Al2O3", ["Al", "O"], 0.5986),
    ("AlN", ["Al", "N"], 0.0000),
    ("4H-SiC", ["Si", "C"], 0.9712),
    ("MoS2", ["Mo", "S"], 0.8920),
    ("AuSi", ["Au", "Si"], 0.4766),  # Intentional FEOL-banned negative control
]


def seed_database(db_path: str | Path = ":memory:") -> sqlite3.Connection:
    conn = init_sqlite_db(db_path)
    for formula, elements, i0_frac in SEED_MATERIALS:
        comp_hash = sha256_bytes(formula.encode("utf-8"))
        banned = 0 if is_cmos_allowed(elements) else 1
        conn.execute(
            "INSERT OR IGNORE INTO materials(reduced_formula, composition_hash, cmos_banned, spin_free_fraction, cost_usd_status) "
            "VALUES (?, ?, ?, ?, '[TBD]')",
            (formula, comp_hash, banned, i0_frac),
        )
    conn.commit()
    return conn


if __name__ == "__main__":
    c = seed_database(":memory:")
    rows = c.execute("SELECT reduced_formula, cmos_banned, spin_free_fraction, cost_usd_status FROM materials").fetchall()
    for r in rows:
        print(dict(r))
    c.close()
