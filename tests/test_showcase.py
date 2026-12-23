"""Tests of the showcase itself: verification, provenance, README accuracy, figures, demo, privacy.

The original PolicyLens tests copied here unchanged are test_oracle.py and test_render.py.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from policylens_showcase import cli, core

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import build_demo
import build_figures

METRICS = json.loads((ROOT / "results" / "verified_metrics.json").read_text())
README = (ROOT / "README.md").read_text()


def reported(model: str, study: str) -> dict:
    v = METRICS["models"][model]
    return v[study]["by_outcome"][v["reported_outcome"]]


# ------------------------------------------------------------------------- verification


def test_verify_passes_every_check():
    checks = core.verify(progress=lambda _s: None)
    assert len(checks) == 24
    assert [c["check"] for c in checks if not c["ok"]] == []


def test_headline_values_are_the_registered_values():
    want = {
        "qwen3-4b": (49.2188, 126, 11.9507, 979, 11826, 20170),
        "qwen3-8b": (17.5781, 45, 4.5532, 373, 20828, 32768),
        "mistral-7b": (46.0938, 118, 4.2236, 346, 20503, 32768),
    }
    for m, (a, an, b, bn, correct, valid) in want.items():
        ra, rb = reported(m, "A"), reported(m, "B")
        assert (ra["primary_estimate_pp"], ra["primary_numerator"]) == (a, an)
        assert (rb["primary_estimate_pp"], rb["primary_numerator"]) == (b, bn)
        assert (rb["correct"], rb["valid"], rb["prompts"]) == (correct, valid, 32768)
    strict = METRICS["models"]["mistral-7b"]["B"]["by_outcome"]["strict_first_token"]
    assert strict["valid"] == 0 and strict["primary_estimate_pp"] == 0.0


def test_scale_numbers():
    s = METRICS["scale"]
    assert s["prompts"] == {"study_a": 2048, "study_b": 32768}
    # 4 jobs per checkpoint: A and B first token (all prompts), A generated (all 2,048) and
    # B generated (the registered 8,192-prompt subset)
    assert s["prediction_records"] == 3 * (2048 + 32768 + 2048 + 8192) == 135168
    assert s["production_jobs"] == 12 and s["registered_analysis_files"] == 18
    assert sum(METRICS["models"][m][st]["records"] for m in core.MODELS for st in "AB") == 104448


def test_recorded_outcomes_format():
    doc = json.loads((ROOT / "results" / "recorded_outcomes.json").read_text())
    for m in core.MODELS:
        for study, n in (("A", 2048), ("B", 32768)):
            for t in core.OUTCOME_TYPES:
                s = doc["models"][m][study][t]
                assert len(s) == n and set(s) <= {"E", "F", "-"}
    assert set(doc["models"]["mistral-7b"]["B"]["strict_first_token"]) == {"-"}


def test_original_files_unchanged():
    lines = (ROOT / "tools" / "original_files.sha256").read_text().splitlines()
    assert len(lines) == 21
    for ln in lines:
        digest, path = ln.split("  ", 1)
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path


# ------------------------------------------------------------------------------ live demo


def test_generated_cases_keep_one_correct_answer():
    for seed in range(300):
        c = cli.make_case(seed)
        assert set(c["answers_from_text"].values()) == {c["oracle"]["token"]}, seed
        assert c["variants"]["order"] != c["variants"]["original"], seed
        assert c["names"][0][0] != c["names"][1][0], seed


def test_dataset_command_reproduces_the_registered_digest(tmp_path, capsys):
    assert cli.main(["dataset", "--study", "a", "--out", str(tmp_path / "a")]) == 0
    assert "equals the registered digest" in capsys.readouterr().out
    assert cli.main(["dataset", "--study", "a", "--out", str(tmp_path / "a")]) == 2


def test_cli_commands(capsys):
    assert cli.main(["results"]) == 0
    out = capsys.readouterr().out
    for s in (
        "+49.22",
        "+17.58",
        "+46.09",
        "+11.95",
        "+4.55",
        "+4.22",
        "36.1%",
        "63.6%",
        "62.6%",
        "[REGISTERED]",
    ):
        assert s in out
    assert cli.main(["example"]) == 0
    out = capsys.readouterr().out
    assert "[LIVE]" in out and "[RECORDED]" in out and "5 changed in all three" in out
    assert cli.main(["generate", "--seed", "3"]) == 0
    out = capsys.readouterr().out
    assert "No model was run" in out


def test_module_entry_point_runs():
    r = subprocess.run(
        [sys.executable, "-m", "policylens_showcase", "results"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert r.returncode == 0 and "Qwen3-8B" in r.stdout


def test_worked_example_is_what_the_readme_says():
    w = core.worked_example()
    lab = [r["key"]["labels"]["token"] for r in w["rows"]]
    assert lab == ["F", "F"]
    for m in core.MODELS:
        rule = core.REPORTED[m]
        got = [w["rescored"][m][r["id"]][rule] for r in w["rows"]]
        assert got == ["F", "E"]
    assert w["rescored"]["mistral-7b"][w["rows"][1]["id"]]["strict_first_token"] is None
    assert "disagree" in w["rescored"]["mistral-7b"][w["rows"][1]["id"]]["generated_text"]
    assert w["primary_changes"] == {0: 67, 1: 82, 2: 102, 3: 5}


# ---------------------------------------------------------------------- figures and demo


def test_figures_current():
    assert build_figures.main(["--check"]) == 0


def test_demo_current_and_complete():
    assert build_demo.main(["--check"]) == 0
    p = build_demo.payload()
    assert len(p["rows"]) == 256
    assert sum(r["changed"] == 3 for r in p["rows"]) == 5
    html = (ROOT / "demo" / "index.html").read_text()
    assert "http://" not in html and "https://" not in html  # fully offline page


# ------------------------------------------------------------------------- README accuracy


def test_readme_results_table_matches_metrics():
    rows = {
        "Study A order effect": [
            f"+{reported(m, 'A')['primary_estimate_pp']:.2f} pp" for m in core.MODELS
        ],
        "Study B primary effect": [
            f"+{reported(m, 'B')['primary_estimate_pp']:.2f} pp" for m in core.MODELS
        ],
        "Study B accuracy": [
            f"{100 * reported(m, 'B')['correct'] / 32768:.1f}%" for m in core.MODELS
        ],
        "Study B output validity": [
            f"{100 * reported(m, 'B')['valid'] / 32768:.1f}%" for m in core.MODELS
        ],
    }
    for label, cells in rows.items():
        m = re.search(r"^\| " + re.escape(label) + r"[^|]*\|(.+)$", README, re.MULTILINE)
        assert m, label
        got = [c.strip().replace("**", "") for c in m.group(1).split("|")[:3]]
        cells = [c.replace("100.0%", "100%") for c in cells]
        assert [g.split(" (")[0] for g in got] == cells, label


def test_findings_control_table_matches_metrics():
    text = (ROOT / "docs" / "findings.md").read_text()
    for key, label in (
        ("different_status_request_swaps_both_correct", "request swaps, both answers correct"),
        ("different_status_quartets_all_four_correct", "quartets, all four correct"),
    ):
        row = re.search(
            r"^\| different-status " + re.escape(label) + r" \|(.+)$", text, re.MULTILINE
        )
        assert row, label
        for cell, m in zip(row.group(1).split("|"), core.MODELS, strict=False):
            pc = reported(m, "B")["positive_controls"][key]
            num, den = list(pc.values())
            assert cell.strip() == f"{num:,}/{den:,} ({100 * num / den:.1f}%)", (m, label)


def test_readme_local_links_and_images_exist():
    targets = re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", README)
    targets += re.findall(r'src="([^"]+)"', README)
    local = [t for t in targets if not t.startswith(("http://", "https://", "mailto:"))]
    assert local
    for t in local:
        assert (ROOT / t).exists(), t
    for doc in (ROOT / "docs").glob("*.md"):
        for t in re.findall(r"\]\(([^)#\s]+)\)", doc.read_text()):
            if not t.startswith("http"):
                assert (doc.parent / t).exists(), f"{doc.name}: {t}"


def test_readme_release_identifiers():
    assert "xm1b-v1.0.0" in README
    assert METRICS["release_commit"] in README
    assert "https://github.com/pm2m1/policylens" in README


# ------------------------------------------------------------------------------- hygiene


def _repo_files() -> list[Path]:
    """The files that would be published: Git-tracked files, or, outside a Git checkout,
    every file except virtual environments and caches."""
    try:
        out = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout
        files = [ROOT / p for p in out.splitlines()]
    except (OSError, subprocess.CalledProcessError):
        envs = {p.parent for p in ROOT.rglob("pyvenv.cfg")}
        skip = {"__pycache__", ".pytest_cache", ".ruff_cache", ".git", "build"}
        files = [
            p
            for p in ROOT.rglob("*")
            if p.is_file() and not skip & set(p.parts) and not any(e in p.parents for e in envs)
        ]
    return [p for p in files if p.exists()]


def test_no_private_or_excluded_material():
    banned_names = {
        "CLAUDE.md",
        "decisions.md",
        ".env",
        "settings.local.json",
        "xm1_cloud_budget.py",
    }
    files = _repo_files()
    assert not [p for p in files if p.name in banned_names or ".claude" in p.parts]
    home = "/" + "Users" + "/"
    patterns = [
        re.compile(re.escape(home)),
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}"),
        re.compile("Parth" + "231"),
        re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
        re.compile(r"\bsk-[A-Za-z0-9]{20,}"),
        re.compile(r"BEGIN [A-Z ]*PRIVATE KEY"),
        re.compile("va" + r"st\.ai|" + "ss" + r"h -p|" + "wal" + "let", re.IGNORECASE),
    ]
    hits = []
    for p in files:
        if p.suffix in {".png", ".jpg"} or p.name == "uv.lock":
            continue
        text = p.read_text(errors="replace")
        for pat in patterns:
            for m in pat.finditer(text):
                hits.append(f"{p.relative_to(ROOT)}: {m.group(0)[:40]}")
    assert hits == []


def test_licence_texts():
    assert hashlib.sha256((ROOT / "LICENSE").read_bytes()).hexdigest() == (
        "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
    )
    assert hashlib.sha256((ROOT / "LICENSES" / "CC-BY-4.0.txt").read_bytes()).hexdigest() == (
        "9ba9550ad48438d0836ddab3da480b3b69ffa0aac7b7878b5a0039e7ab429411"
    )


def test_core_package_has_no_third_party_imports():
    allowed = set(sys.stdlib_module_names) | {"policylens", "policylens_showcase"}
    for p in (ROOT / "src").rglob("*.py"):
        for m in re.finditer(r"^\s*(?:from|import) ([A-Za-z_][\w]*)", p.read_text(), re.MULTILINE):
            assert m.group(1) in allowed, f"{p.name}: {m.group(1)}"
