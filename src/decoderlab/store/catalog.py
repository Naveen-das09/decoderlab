"""Single-file SQLite experiment catalog + Parquet dual-mode shot reservoir store."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from decoderlab.schemas import RunRecord


class RunStore:
    """Reproducible experiment store combining SQLite metadata with Parquet shot reservoirs."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir = self.db_path.parent / "artifacts"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    suite_id TEXT NOT NULL,
                    code_family TEXT NOT NULL,
                    decoder_name TEXT NOT NULL,
                    simulation_mode TEXT NOT NULL,
                    basis TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    validated INTEGER NOT NULL,
                    record_json TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_suite ON runs(suite_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_family ON runs(code_family)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_decoder ON runs(decoder_name)")

    def _shots_path(self, run_id: str) -> Path:
        return self.artifacts_dir / run_id / "shots.parquet"

    def save_run(
        self,
        record: RunRecord,
        shot_reservoir: list[dict[str, Any]] | None = None,
    ) -> str:
        """Persist a RunRecord to SQLite and optional capped shot reservoir to Parquet."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, suite_id, code_family, decoder_name, simulation_mode,
                    basis, created_at, validated, record_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.run_id,
                    record.suite_id,
                    record.code_config.family,
                    record.decoder_config.name,
                    record.simulation_mode,
                    record.basis,
                    record.created_at.isoformat(),
                    1 if record.validated else 0,
                    record.model_dump_json(),
                ),
            )

        if shot_reservoir is not None and len(shot_reservoir) > 0:
            shots_path = self._shots_path(record.run_id)
            shots_path.parent.mkdir(parents=True, exist_ok=True)
            rows_json = [json.dumps(row) for row in shot_reservoir]
            table = pa.table(
                {
                    "shot_id": pa.array(
                        [int(r["shot_id"]) for r in shot_reservoir], type=pa.int64()
                    ),
                    "mode": pa.array([str(r["mode"]) for r in shot_reservoir], type=pa.string()),
                    "logical_error": pa.array(
                        [bool(r["logical_error"]) for r in shot_reservoir], type=pa.bool_()
                    ),
                    "payload_json": pa.array(rows_json, type=pa.string()),
                }
            )
            pq.write_table(table, shots_path, compression="zstd")

        return record.run_id

    def get_run(self, run_id: str) -> RunRecord:
        """Fetch a single RunRecord by run_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT record_json FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Run '{run_id}' not found in {self.db_path}")
        return RunRecord.model_validate_json(row["record_json"])

    def list_runs(
        self,
        *,
        suite_id: str | None = None,
        code_family: str | None = None,
        decoder_name: str | None = None,
    ) -> list[RunRecord]:
        """Query stored RunRecords with optional equality filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if suite_id is not None:
            clauses.append("suite_id = ?")
            params.append(suite_id)
        if code_family is not None:
            clauses.append("code_family = ?")
            params.append(code_family)
        if decoder_name is not None:
            clauses.append("decoder_name = ?")
            params.append(decoder_name)

        sql = "SELECT record_json FROM runs"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at ASC"

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [RunRecord.model_validate_json(r["record_json"]) for r in rows]

    def load_shots(self, run_id: str) -> list[dict[str, Any]]:
        """Load the curated dual-schema shot reservoir for a given run_id."""
        shots_path = self._shots_path(run_id)
        if not shots_path.exists():
            return []
        table = pq.read_table(shots_path)
        return [json.loads(raw) for raw in table["payload_json"].to_pylist()]
