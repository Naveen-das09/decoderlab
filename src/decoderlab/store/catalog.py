"""Single-file SQLite experiment catalog + Parquet dual-mode shot reservoir store."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from decoderlab.schemas import (
    CustomCodeRecord,
    LatencyProfileRecord,
    ModelManifest,
    QuantFlipRecord,
    RunRecord,
)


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
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS latency_profiles (
                    profile_id TEXT PRIMARY KEY,
                    suite_id TEXT NOT NULL,
                    decoder_name TEXT NOT NULL,
                    runtime TEXT NOT NULL,
                    batch_size INTEGER NOT NULL,
                    record_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS quant_flips (
                    flip_id TEXT PRIMARY KEY,
                    suite_id TEXT NOT NULL,
                    quant_mode TEXT NOT NULL,
                    record_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS model_manifests (
                    model_id TEXT PRIMARY KEY,
                    arch TEXT NOT NULL,
                    precision TEXT NOT NULL,
                    record_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_traces (
                    trace_id TEXT PRIMARY KEY,
                    suite_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    record_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS custom_codes (
                    code_id TEXT PRIMARY KEY,
                    family TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    record_json TEXT NOT NULL
                )
                """
            )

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

    def save_latency_profile(self, record: LatencyProfileRecord) -> str:
        """Persist a LatencyProfileRecord to SQLite."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO latency_profiles (
                    profile_id, suite_id, decoder_name, runtime, batch_size, record_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record.profile_id,
                    record.suite_id,
                    record.decoder_name,
                    record.runtime,
                    record.batch_size,
                    record.model_dump_json(),
                ),
            )
        return record.profile_id

    def list_latency_profiles(
        self,
        *,
        suite_id: str | None = None,
        batch_size: int | None = None,
    ) -> list[LatencyProfileRecord]:
        """List stored latency profiles with optional filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if suite_id is not None:
            clauses.append("suite_id = ?")
            params.append(suite_id)
        if batch_size is not None:
            clauses.append("batch_size = ?")
            params.append(batch_size)
        sql = "SELECT record_json FROM latency_profiles"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [LatencyProfileRecord.model_validate_json(r["record_json"]) for r in rows]

    def save_quant_flip(self, record: QuantFlipRecord) -> str:
        """Persist a QuantFlipRecord to SQLite."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO quant_flips (
                    flip_id, suite_id, quant_mode, record_json
                ) VALUES (?, ?, ?, ?)
                """,
                (record.flip_id, record.suite_id, record.quant_mode, record.model_dump_json()),
            )
        return record.flip_id

    def list_quant_flips(self, *, suite_id: str | None = None) -> list[QuantFlipRecord]:
        """List stored FP32-vs-INT8 quantization flip diagnostics."""
        sql = "SELECT record_json FROM quant_flips"
        params: list[Any] = []
        if suite_id is not None:
            sql += " WHERE suite_id = ?"
            params.append(suite_id)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [QuantFlipRecord.model_validate_json(r["record_json"]) for r in rows]

    def save_model_manifest(self, manifest: ModelManifest) -> str:
        """Persist a ModelManifest to SQLite."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO model_manifests (
                    model_id, arch, precision, record_json
                ) VALUES (?, ?, ?, ?)
                """,
                (manifest.model_id, manifest.arch, manifest.precision, manifest.model_dump_json()),
            )
        return manifest.model_id

    def list_model_manifests(self) -> list[ModelManifest]:
        """List all registered ModelManifests."""
        with self._connect() as conn:
            rows = conn.execute("SELECT record_json FROM model_manifests").fetchall()
        return [ModelManifest.model_validate_json(r["record_json"]) for r in rows]

    def save_agent_trace(
        self, trace_id: str, suite_id: str, created_at: str, payload: dict[str, Any]
    ) -> str:
        """Persist a structured agent diagnosis trace."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO agent_traces (
                    trace_id, suite_id, created_at, record_json
                ) VALUES (?, ?, ?, ?)
                """,
                (trace_id, suite_id, created_at, json.dumps(payload)),
            )
        return trace_id

    def list_agent_traces(self, *, suite_id: str | None = None) -> list[dict[str, Any]]:
        """List saved agent diagnosis traces."""
        sql = "SELECT record_json FROM agent_traces"
        params: list[Any] = []
        if suite_id is not None:
            sql += " WHERE suite_id = ?"
            params.append(suite_id)
        sql += " ORDER BY created_at DESC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [json.loads(r["record_json"]) for r in rows]

    def save_custom_code(self, record: CustomCodeRecord) -> str:
        """Persist a verified user-defined algebraic CSS code into SQLite."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO custom_codes (
                    code_id, family, created_at, record_json
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    record.code_id,
                    record.code_config.family,
                    record.created_at.isoformat(),
                    record.model_dump_json(),
                ),
            )
        return record.code_id

    def get_custom_code(self, code_id: str) -> CustomCodeRecord | None:
        """Fetch a saved custom code by its code_id (returns None if not found)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT record_json FROM custom_codes WHERE code_id = ?", (code_id.lower().strip(),)
            ).fetchone()
        if row is None:
            return None
        return CustomCodeRecord.model_validate_json(row["record_json"])

    def list_custom_codes(self) -> list[CustomCodeRecord]:
        """List all persisted custom codes ordered by creation time."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT record_json FROM custom_codes ORDER BY created_at ASC"
            ).fetchall()
        return [CustomCodeRecord.model_validate_json(r["record_json"]) for r in rows]

    def delete_custom_code(self, code_id: str) -> bool:
        """Delete a saved custom code by code_id. Returns True if a row was removed."""
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM custom_codes WHERE code_id = ?", (code_id.lower().strip(),)
            )
            return cur.rowcount > 0
