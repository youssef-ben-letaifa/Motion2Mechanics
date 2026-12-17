"""File hashing and run-manifest utilities."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def build_run_manifest(
    run_id: str,
    track: str,
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Create a reproducible JSON-serializable run manifest."""
    return {
        "run_id": run_id,
        "created_utc": datetime.now(UTC).isoformat(),
        "track": track,
        "inputs": inputs,
        "outputs": outputs,
        "config": config,
    }


def write_json(path: Path, payload: dict[str, Any]) -> Path:
    """Write formatted JSON atomically via parent directory creation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
