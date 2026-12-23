"""Helpers shared by tests that read or deliberately corrupt a generated run."""

import json
from pathlib import Path

from policylens.artifacts import read_jsonl, sha256_file, write_json, write_jsonl
from policylens.generate import run_digest


def load(run: Path, name: str) -> list[dict]:
    return read_jsonl(run / name)


def rewrite(run: Path, name: str, rows: list[dict], refresh_manifest: bool = True) -> None:
    """Replace a data file. By default refresh its manifest entry and the run digest so that
    only the semantic check under test can fail, not the hash check."""
    write_jsonl(run / name, rows)
    if refresh_manifest:
        manifest = json.loads((run / "manifest.json").read_text())
        manifest["files"][name] = {"sha256": sha256_file(run / name), "rows": len(rows)}
        manifest["run_digest"] = run_digest(manifest["files"])
        write_json(run / "manifest.json", manifest)
