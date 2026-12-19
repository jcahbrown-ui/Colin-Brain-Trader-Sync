"""Saved Generations Vault refactored into an immutable, SHA-256 verified model registry."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_feature_schema_hash(feature_names: list[str]) -> str:
    canonical = json.dumps(feature_names, separators=(",", ":"))
    return sha256_bytes(canonical.encode("utf-8"))


@dataclass
class ArtifactManifest:
    artifact_id: str
    generation: int
    backend: str                     # "xgboost" | "torch_mlp"
    stage: str                       # "benchmark_floor" | "candidate" | "promoted" | "rejected"
    symbol: str
    asset_class: str
    feature_names: list[str]
    feature_schema_hash: str
    hyperparams: dict[str, Any]
    dataset_sha256: str
    split_summary: dict[str, Any]
    metrics_1x: dict[str, float | int]
    metrics_2x: dict[str, float | int]
    regime_metrics_1x: dict[str, dict[str, float | int]]
    regime_metrics_2x: dict[str, dict[str, float | int]]
    weights_file: str
    weights_sha256: str
    scaler_file: str | None = None
    promotion_decision: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GenerationsVault:
    """Atomic, SQLite-indexed artifact store with strict integrity checks (no pickle)."""

    def __init__(self, root: Path | str = "artifacts"):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "vault.db"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS generations (
                    artifact_id TEXT PRIMARY KEY,
                    generation INTEGER NOT NULL,
                    backend TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    sharpe_1x REAL NOT NULL,
                    sharpe_2x REAL NOT NULL,
                    max_dd_2x REAL NOT NULL,
                    profit_factor_2x REAL NOT NULL,
                    win_rate_2x REAL NOT NULL,
                    weights_sha256 TEXT NOT NULL,
                    manifest_rel_path TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _ensure_within(self, child: Path, parent: Path, label: str) -> Path:
        resolved_parent = parent.resolve()
        resolved_child = child.resolve()
        if resolved_child == resolved_parent or not resolved_child.is_relative_to(resolved_parent):
            raise ValueError(f"{label} path escaped allowed directory.")
        return resolved_child

    def _validate_metrics_dict(self, metrics: dict[str, Any], label: str) -> None:
        required = (
            "sharpe", "sortino", "max_drawdown", "profit_factor",
            "win_rate", "total_return", "avg_turnover", "trade_count", "fee_multiplier",
        )
        if not isinstance(metrics, dict):
            raise ValueError(f"Malformed manifest: {label} must be an object.")
        for key in required:
            if key not in metrics:
                raise ValueError(f"Malformed manifest: {label} missing '{key}'.")
            val = metrics[key]
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
                raise ValueError(f"Malformed manifest: {label}.{key} is non-finite or invalid.")

    def _reject_json_constant(self, token: str) -> Any:
        raise ValueError(f"Malformed manifest JSON: non-standard numeric token '{token}' rejected.")

    def allocate_artifact_dir(self, generation: int, backend: str) -> tuple[str, Path]:
        safe_backend = "".join(ch for ch in backend if ch.isalnum() or ch == "_") or "model"
        artifact_id = f"gen{int(generation)}_{safe_backend}_{uuid.uuid4().hex[:8]}"
        artifact_dir = self._ensure_within(self.root / artifact_id, self.root, "Artifact")
        artifact_dir.mkdir(parents=True, exist_ok=False)
        return artifact_id, artifact_dir

    def register(self, artifact_dir: Path, manifest: ArtifactManifest) -> Path:
        """Atomically write manifest.json and insert record into vault.db."""
        resolved_dir = self._ensure_within(artifact_dir, self.root, "Artifact directory")
        self._validate_metrics_dict(manifest.metrics_1x, "metrics_1x")
        self._validate_metrics_dict(manifest.metrics_2x, "metrics_2x")

        tmp_path = resolved_dir / "manifest.json.tmp"
        final_path = resolved_dir / "manifest.json"
        payload = json.dumps(manifest.to_dict(), indent=2, allow_nan=False)
        tmp_path.write_text(payload, encoding="utf-8")
        tmp_path.replace(final_path)

        rel_manifest = str(final_path.relative_to(self.root))
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO generations (
                    artifact_id, generation, backend, stage, symbol,
                    sharpe_1x, sharpe_2x, max_dd_2x, profit_factor_2x, win_rate_2x,
                    weights_sha256, manifest_rel_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    manifest.artifact_id,
                    manifest.generation,
                    manifest.backend,
                    manifest.stage,
                    manifest.symbol,
                    float(manifest.metrics_1x["sharpe"]),
                    float(manifest.metrics_2x["sharpe"]),
                    float(manifest.metrics_2x["max_drawdown"]),
                    float(manifest.metrics_2x["profit_factor"]),
                    float(manifest.metrics_2x["win_rate"]),
                    manifest.weights_sha256,
                    rel_manifest,
                    manifest.created_at,
                ),
            )
            conn.commit()
        return final_path

    def load_manifest(self, artifact_id: str) -> tuple[ArtifactManifest, Path]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT manifest_rel_path FROM generations WHERE artifact_id = ?",
                (artifact_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Artifact not found in vault: {artifact_id}")

        manifest_path = self._ensure_within(self.root / row["manifest_rel_path"], self.root, "Manifest")
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest file missing for artifact '{artifact_id}'.")

        try:
            raw = json.loads(
                manifest_path.read_text(encoding="utf-8"),
                parse_constant=self._reject_json_constant,
            )
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed manifest JSON for '{artifact_id}': {exc}") from exc

        if not isinstance(raw, dict):
            raise ValueError(f"Malformed manifest for '{artifact_id}': expected JSON object.")

        allowed_names = {f.name for f in fields(ArtifactManifest)}
        unknown = set(raw) - allowed_names
        if unknown:
            raise ValueError(f"Malformed manifest for '{artifact_id}': unexpected fields {sorted(unknown)}.")

        try:
            manifest = ArtifactManifest(**raw)
        except TypeError as exc:
            raise ValueError(f"Malformed manifest for '{artifact_id}': {exc}") from exc

        self._validate_metrics_dict(manifest.metrics_1x, "metrics_1x")
        self._validate_metrics_dict(manifest.metrics_2x, "metrics_2x")
        return manifest, manifest_path.parent

    def verify_integrity(self, artifact_id: str) -> bool:
        """Verify stored weights match the recorded SHA-256 checksum."""
        manifest, artifact_dir = self.load_manifest(artifact_id)
        weights_path = self._ensure_within(artifact_dir / manifest.weights_file, artifact_dir, "Weights")
        if not weights_path.exists():
            return False
        return sha256_file(weights_path) == manifest.weights_sha256

    def get_benchmark_floor(self, symbol: str) -> tuple[ArtifactManifest, Path] | None:
        """Fetch the most recent XGBoost benchmark_floor artifact for a symbol."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT artifact_id FROM generations
                WHERE stage = 'benchmark_floor' AND symbol = ?
                ORDER BY created_at DESC LIMIT 1
                """,
                (symbol,),
            ).fetchone()
        if row is None:
            return None
        return self.load_manifest(row["artifact_id"])

    def list_by_stage(self, stage: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if stage:
                rows = conn.execute(
                    "SELECT * FROM generations WHERE stage = ? ORDER BY sharpe_2x DESC",
                    (stage,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM generations ORDER BY created_at DESC"
                ).fetchall()
        return [dict(r) for r in rows]

    def list_paginated(
        self,
        offset: int = 0,
        limit: int = 50,
        stage: str | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return lightweight SQLite summary rows for virtualized Vault paging (1,000+ brains)."""
        safe_offset = max(0, int(offset))
        safe_limit = max(1, min(500, int(limit)))
        with self._connect() as conn:
            if stage:
                total = int(
                    conn.execute("SELECT COUNT(*) FROM generations WHERE stage = ?", (stage,)).fetchone()[0]
                )
                rows = conn.execute(
                    "SELECT * FROM generations WHERE stage = ? ORDER BY sharpe_2x DESC LIMIT ? OFFSET ?",
                    (stage, safe_limit, safe_offset),
                ).fetchall()
            else:
                total = int(conn.execute("SELECT COUNT(*) FROM generations").fetchone()[0])
                rows = conn.execute(
                    "SELECT * FROM generations ORDER BY generation ASC, created_at DESC LIMIT ? OFFSET ?",
                    (safe_limit, safe_offset),
                ).fetchall()
        return [
            {
                **dict(r),
                "display_name": f"Colin #{max(1, int(r['generation']) + 1)}",
            }
            for r in rows
        ], total
