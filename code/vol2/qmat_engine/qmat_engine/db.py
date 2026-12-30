"""3NF relational schema for Q-MAT Discovery Engine (SQLite default; PostgreSQL-ready)."""
import sqlite3
from pathlib import Path

EPISTEMIC_TAGS = ("FACT", "EXP", "EXP-ARCHIVE", "EXP-PARTNER", "COMP", "HYP", "QMAT")

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS epistemic_tags (
    tag TEXT PRIMARY KEY,
    description TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS materials (
    material_id INTEGER PRIMARY KEY AUTOINCREMENT,
    reduced_formula TEXT NOT NULL,
    composition_hash TEXT NOT NULL UNIQUE,
    cmos_banned INTEGER NOT NULL DEFAULT 0,
    spin_free_fraction REAL CHECK (spin_free_fraction BETWEEN 0.0 AND 1.0),
    cost_usd_status TEXT NOT NULL DEFAULT '[TBD]'
);

CREATE TABLE IF NOT EXISTS structures (
    structure_id INTEGER PRIMARY KEY AUTOINCREMENT,
    material_id INTEGER NOT NULL REFERENCES materials(material_id),
    space_group TEXT,
    structure_json TEXT NOT NULL,
    structure_sha256 TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS dft_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    structure_id INTEGER NOT NULL REFERENCES structures(structure_id),
    tag TEXT NOT NULL REFERENCES epistemic_tags(tag),
    functional TEXT NOT NULL,
    ecutwfc_ry REAL NOT NULL,
    kmesh TEXT NOT NULL,
    pseudo_sha256 TEXT NOT NULL,
    cache_key TEXT NOT NULL UNIQUE,
    converged INTEGER NOT NULL DEFAULT 0,
    energy_above_hull_ev REAL,
    bandgap_ev REAL,
    failure_reason TEXT
);

CREATE TABLE IF NOT EXISTS defects (
    defect_id INTEGER PRIMARY KEY AUTOINCREMENT,
    structure_id INTEGER NOT NULL REFERENCES structures(structure_id),
    tag TEXT NOT NULL REFERENCES epistemic_tags(tag),
    defect_symbol TEXT NOT NULL,
    charge_state INTEGER NOT NULL,
    formation_energy_ev REAL,
    fnv_corrected INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS ml_models (
    model_id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    dataset_sha256 TEXT NOT NULL,
    split_strategy TEXT NOT NULL,
    mae REAL,
    ece REAL,
    model_card_path TEXT
);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    material_id INTEGER NOT NULL REFERENCES materials(material_id),
    model_id INTEGER NOT NULL REFERENCES ml_models(model_id),
    tag TEXT NOT NULL DEFAULT 'COMP' CHECK (tag = 'COMP') REFERENCES epistemic_tags(tag),
    target_name TEXT NOT NULL,
    mean_value REAL NOT NULL,
    epistemic_std REAL NOT NULL CHECK (epistemic_std >= 0.0)
);

CREATE TABLE IF NOT EXISTS experimental_lots (
    lot_id INTEGER PRIMARY KEY AUTOINCREMENT,
    material_id INTEGER NOT NULL REFERENCES materials(material_id),
    tag TEXT NOT NULL CHECK (tag IN ('EXP', 'EXP-ARCHIVE', 'EXP-PARTNER')) REFERENCES epistemic_tags(tag),
    growth_method TEXT NOT NULL,
    lot_code TEXT NOT NULL UNIQUE,
    notes TEXT
);
"""


def init_sqlite_db(db_path: str | Path = ":memory:") -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    conn.executemany(
        "INSERT OR IGNORE INTO epistemic_tags(tag, description) VALUES (?, ?)",
        [
            ("FACT", "Established physical law or standard reference"),
            ("EXP", "Published peer-reviewed experimental result"),
            ("EXP-ARCHIVE", "Open archived raw experimental dataset"),
            ("EXP-PARTNER", "External lab or foundry experimental run"),
            ("COMP", "Simulation (DFT/MD) or ML prediction"),
            ("HYP", "Testable hypothesis"),
            ("QMAT", "Original Q-MAT design or planned experiment"),
        ],
    )
    conn.commit()
    return conn
