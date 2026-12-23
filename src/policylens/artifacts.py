"""Deterministic JSON/JSONL writing, reading and hashing. No timestamps, no absolute paths."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def dumps(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_bytes("".join(dumps(row) + "\n" for row in rows).encode("ascii"))


def write_json(path: Path, obj: object) -> None:
    path.write_bytes((json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode())


def read_jsonl(path: Path) -> list[dict]:
    """Read JSONL strictly: every line must be a JSON object. Errors name the line."""
    rows = []
    for number, line in enumerate(path.read_text(encoding="ascii").splitlines(), start=1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name}:{number}: invalid JSON ({exc.msg})") from None
        if not isinstance(row, dict):
            raise ValueError(f"{path.name}:{number}: expected a JSON object")
        rows.append(row)
    return rows


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
