"""Offline checks and data access for the showcase. Standard library only; no model is run.

Three kinds of output are kept apart everywhere in this package:
- LIVE: computed now, deterministically, by the original PolicyLens code (datasets, prompts,
  reference-oracle answers, rescoring of stored records, recomputed statistics);
- RECORDED: historical model outputs from the original xm1b runs (never generated here);
- REGISTERED: the release's registered analysis values, copied into
  results/verified_metrics.json.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

from policylens import position_study as ps
from policylens import xm1_analysis as xa
from policylens import xm1_design as xd
from policylens import xm1_scoring as xs
from policylens_showcase.metrics import study_a_summary, study_b_summary

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
SELECTION = {"A": DATA / "name_selection_study_a.json", "B": DATA / "name_selection_study_b.json"}
OUTCOMES_FILE = ROOT / "results" / "recorded_outcomes.json"
METRICS_FILE = ROOT / "results" / "verified_metrics.json"
EXAMPLE_FILE = ROOT / "examples" / "worked_example.json"
MODELS = ("qwen3-4b", "qwen3-8b", "mistral-7b")
OUTCOME_TYPES = ("strict_first_token", "variant_first_token")


class ShowcaseError(RuntimeError):
    pass


def _require_checkout() -> None:
    if not METRICS_FILE.exists():
        raise ShowcaseError(
            "results/ not found next to src/: run from a clone of the showcase repository "
            "(an editable install or PYTHONPATH=src)"
        )


def load_json(path: Path) -> dict:
    _require_checkout()
    return json.loads(path.read_text())


@contextmanager
def datasets():
    """Regenerate both frozen datasets from the name selections, in a temporary directory.
    Yields {"A": data, "B": data}, each as loaded by the original `load` functions."""
    with tempfile.TemporaryDirectory(prefix="policylens-showcase-") as tmp:
        a, b = Path(tmp) / "study_a", Path(tmp) / "study_b"
        ps.write_dataset(SELECTION["A"], a)
        xd.write_dataset(SELECTION["B"], b)
        yield {"A": ps.load(a), "B": xd.load(b)}


def ids_sha256(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def decode(encoded: str, ids: list[str]) -> dict[str, str | None]:
    """Recorded outcome string -> {prompt id: "E" | "F" | None}, ids in sorted order."""
    ids = sorted(ids)
    if len(encoded) != len(ids) or set(encoded) - {"E", "F", "-"}:
        raise ShowcaseError("recorded outcome string does not match the dataset")
    return {i: (c if c != "-" else None) for i, c in zip(ids, encoded, strict=True)}


def recompute(study: str, data: dict, letters: dict[str, str | None]) -> dict:
    """Run the original frozen analysis on one configuration's outcomes of one type."""
    if study == "A":
        return study_a_summary(xa.study_a(data, xa.study_a_queues(data["keys"], letters)))
    return study_b_summary(xa.study_b(data, letters))


def scoring_cfg(job: dict) -> dict:
    s = job["scoring"]
    return {
        "config_id": job["job_id"],
        "vocab_size": s["vocab_size"],
        "letter_ids": s["letter_ids"],
        "variant_ids": s["variant_ids"],
        "max_new_tokens": s["max_new_tokens"],
        "channel": s["channel"],
    }


def rescore_example(example: dict, prompt_sha: dict[str, str]) -> dict:
    """Rescore the stored raw records of the worked example with the original scoring code.
    Every record is checked against its configuration and the regenerated prompt hash."""
    out: dict[str, dict] = {}
    for model, jobs in example["models"].items():
        ft, gen = jobs["first_token"], jobs["generate"]
        cft, cgen = scoring_cfg(ft), scoring_cfg(gen)
        out[model] = {}
        for rec in ft["records"]:
            xs.check_first_token(rec, cft, prompt_sha[rec["id"]])
            out[model][rec["id"]] = {
                "winner_text": rec["winner_text"],
                "strict_first_token": xs.first_token_letter(rec, cft),
                "variant_first_token": xs.first_token_variant_letter(rec, cft),
                "logit_E": rec["logit_E"],
                "logit_F": rec["logit_F"],
            }
        for rec in gen["records"]:
            g = xs.generated_outcomes(rec, cgen, prompt_sha[rec["id"]])
            out[model][rec["id"]].update(
                {
                    "generated_text": rec["response_text"],
                    "strict_generated": g["strict"],
                    "lenient_generated": g["lenient"],
                }
            )
    return out


REPORTED = {
    "qwen3-4b": "strict_first_token",
    "qwen3-8b": "strict_first_token",
    "mistral-7b": "variant_first_token",
}


def primary_changes(data_a: dict, outcomes: dict) -> dict:
    """Study A primary comparisons by how many checkpoints changed queue between the two
    orders (reported outcome rule; invalid counts as its own state). Descriptive only."""
    ids = list(data_a["keys"])
    queues = {
        m: xa.study_a_queues(data_a["keys"], decode(outcomes["models"][m]["A"][REPORTED[m]], ids))
        for m in MODELS
    }
    counts = {n: 0 for n in range(len(MODELS) + 1)}
    for match in data_a["order"]:
        if match["primary"]:
            n = sum(queues[m][match["first"]] != queues[m][match["second"]] for m in MODELS)
            counts[n] += 1
    return counts


def verify(progress=print) -> list[dict]:
    """Every check the showcase can run offline. Returns [{check, ok, detail}]."""
    metrics, outcomes = load_json(METRICS_FILE), load_json(OUTCOMES_FILE)
    example = load_json(EXAMPLE_FILE)
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        progress(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}")

    with datasets() as data:
        for study, key in (("A", "study_a"), ("B", "study_b")):
            got = data[study]["manifest"]["dataset_digest"]
            want = metrics["datasets"][key]["dataset_digest"]
            add(
                f"Study {study} dataset regenerated, digest equals the registered digest",
                got == want,
                got[:16],
            )
            add(
                f"Study {study} prompt IDs match the recorded outcomes",
                ids_sha256(data[study]["keys"]) == outcomes["ids_sha256"][study],
            )
        n_a, n_b = len(data["A"]["keys"]), len(data["B"]["keys"])
        add("prompt count 2,048 + 32,768 = 34,816", (n_a, n_b) == (2048, 32768), f"{n_a} + {n_b}")

        for model in MODELS:
            for study in ("A", "B"):
                ids = list(data[study]["keys"])
                for t in OUTCOME_TYPES:
                    letters = decode(outcomes["models"][model][study][t], ids)
                    got = recompute(study, data[study], letters)
                    want = metrics["models"][model][study]["by_outcome"][t]
                    add(
                        f"{model} Study {study} {t}: recomputed = registered",
                        got == want,
                        f"{got['primary_estimate_pp']:+.4f} pp",
                    )

        changes = primary_changes(data["A"], outcomes)
        add(
            "worked example selection: 5 of 256 primary comparisons changed in all three",
            changes[3] == 5 and sum(changes.values()) == 256,
            str(changes),
        )
        prompt_sha = {i: data["A"]["keys"][i]["prompt_sha256"] for i in example["prompt_ids"]}
        rescored = rescore_example(example, prompt_sha)
        ids = list(data["A"]["keys"])
        for model in MODELS:
            for t in OUTCOME_TYPES:
                letters = decode(outcomes["models"][model]["A"][t], ids)
                same = all(rescored[model][i][t] == letters[i] for i in example["prompt_ids"])
                add(f"{model} worked example: raw records rescore to the recorded {t}", same)
    return checks


def worked_example() -> dict:
    """Everything the `example` command shows, assembled from live and recorded parts."""
    example = load_json(EXAMPLE_FILE)
    with datasets() as data:
        a = data["A"]
        rows = [
            {"id": i, "key": a["keys"][i], "prompt": a["text"][i]} for i in example["prompt_ids"]
        ]
        prompt_sha = {i: a["keys"][i]["prompt_sha256"] for i in example["prompt_ids"]}
        for r in rows:
            if hashlib.sha256(r["prompt"].encode()).hexdigest() != prompt_sha[r["id"]]:
                raise ShowcaseError(f"{r['id']}: regenerated prompt differs from the recorded one")
            for jobs in example["models"].values():
                for job in jobs.values():
                    for rec in job["records"]:
                        if rec["prompt_sha256"] != prompt_sha[rec["id"]]:
                            raise ShowcaseError(f"{rec['id']}: record bound to another prompt")
        rescored = rescore_example(example, prompt_sha)
        digest = a["manifest"]["dataset_digest"]
        changes = primary_changes(a, load_json(OUTCOMES_FILE))
    return {
        "example": example,
        "rows": rows,
        "rescored": rescored,
        "dataset_digest": digest,
        "primary_changes": changes,
    }
