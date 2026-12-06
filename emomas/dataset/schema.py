"""
emomas_master_dataset DDL — portable across SQLite (tests here) and Postgres
(JSONB in production). JSON columns are TEXT in SQLite; swap to JSONB when the
pod's own postgres_a/b/c is the backend.

Types are chosen to be correct on Postgres, not just SQLite (which ignores
declared sizes): created_unix_ms holds epoch milliseconds (~1.7e12) and needs
BIGINT; target_value needs DOUBLE PRECISION (Postgres REAL is float4).
"""

from .envelope import SOURCE_ORIGINS, UTILITY_DIRECTIONS


def _in_list(values) -> str:
    return ", ".join(f"'{v}'" for v in values)


# {json} is substituted per backend.
_DDL = f"""
CREATE TABLE IF NOT EXISTS emomas_master_dataset (
    global_id            TEXT PRIMARY KEY,
    dataset_id           TEXT NOT NULL,
    parent_global_id     TEXT REFERENCES emomas_master_dataset(global_id),
    source_origin        TEXT NOT NULL
                         CHECK (source_origin IN ({_in_list(SOURCE_ORIGINS)})),
    evolution_epoch      INTEGER NOT NULL DEFAULT 0 CHECK (evolution_epoch >= 0),
    negotiator_role      TEXT,
    opponent_role        TEXT,
    target_value         DOUBLE PRECISION,
    opponent_demand      TEXT,
    metric_unit          TEXT,
    utility_direction    TEXT NOT NULL
                         CHECK (utility_direction IN ({_in_list(UTILITY_DIRECTIONS)})),
    constant_anchor      TEXT,
    state_calibration    {{json}},
    risk_and_constraints {{json}},
    psychological_fields {{json}},
    tension_archetype    TEXT,
    domain_payload       {{json}},
    embedding            {{json}},
    is_winning           INTEGER NOT NULL DEFAULT 0 CHECK (is_winning IN (0, 1)),
    created_unix_ms      BIGINT,
    -- a seed is always a root; every derived row has a parent
    CHECK ((source_origin = 'skill_seed') = (parent_global_id IS NULL))
);
"""

# One row per verifier objective whose win was harvested. Written in the same
# transaction as the harvested rows, so a RewardAndScrapeCommand delivered twice
# cannot harvest twice (the primary win bypasses the dedup gate).
_HARVEST_LOG_DDL = """
CREATE TABLE IF NOT EXISTS emomas_harvest_log (
    objective_id       TEXT PRIMARY KEY,
    winning_global_id  TEXT NOT NULL REFERENCES emomas_master_dataset(global_id),
    inserted_count     INTEGER NOT NULL,
    harvested_unix_ms  BIGINT NOT NULL
);
"""

_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_emd_dataset ON emomas_master_dataset(dataset_id);",
    "CREATE INDEX IF NOT EXISTS idx_emd_parent  ON emomas_master_dataset(parent_global_id);",
    "CREATE INDEX IF NOT EXISTS idx_emd_origin  ON emomas_master_dataset(source_origin);",
    "CREATE INDEX IF NOT EXISTS idx_emd_epoch   ON emomas_master_dataset(evolution_epoch);",
]


def apply_schema(conn, backend: str = "sqlite") -> None:
    if backend not in ("sqlite", "postgres"):
        raise ValueError(f"unknown backend {backend!r}")
    json_type = "JSONB" if backend == "postgres" else "TEXT"
    ddl = _DDL.replace("{json}", json_type)
    cur = conn.cursor()
    if backend == "sqlite":
        conn.commit()                              # PRAGMA is a no-op inside a transaction
        cur.execute("PRAGMA foreign_keys = ON")    # SQLite ignores FKs unless asked
    cur.execute(ddl)
    cur.execute(_HARVEST_LOG_DDL)
    for ix in _INDEXES:
        cur.execute(ix)
    conn.commit()
    # Umbrella & Guardrails protocol traces live beside the master dataset
    # (umbrella_store.py); they reference it, so they are created after it.
    from .umbrella_store import apply_umbrella_schema
    apply_umbrella_schema(conn, backend)
