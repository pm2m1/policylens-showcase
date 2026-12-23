"""Rebuild the showcase's recorded-result files from the PolicyLens xm1b data deposit.

    python3 -I tools/extract_from_deposit.py DEPOSIT_DIR

DEPOSIT_DIR is the data deposit of release xm1b-v1.0.0 (it holds `registered_analysis/` and
`results/`). The deposit is not yet published; until it is, this script documents exactly how
the three files below were made, and `python -m policylens_showcase verify` checks them
against the regenerated datasets and the registered numbers.

Writes (refusing to overwrite unless --force):
- results/recorded_outcomes.json: the registered per-prompt first-token outcomes, copied from
  the registered analysis files (one character per prompt, nothing re-scored);
- results/verified_metrics.json: registered values copied from the same files, each with its
  source file and SHA-256;
- examples/worked_example.json: for two Study A prompts and all three checkpoints, only the
  record fields the original scoring code reads (xm1_scoring.FIRST_TOKEN_FIELDS, the
  generated-answer fields and the winning token's text), with the frozen scoring settings.
  Other execution metadata (input-token hashes, token counts, generated token IDs, job
  hashes) is left out; the archives' SHA-256 values are kept for provenance.

Standard library only. It reads model outputs; it never runs a model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from policylens.xm1_scoring import FIRST_TOKEN_FIELDS

GENERATE_FIELDS = (
    "id",
    "config_id",
    "prompt_sha256",
    "finish_reason",
    "n_new_tokens",
    "response_text",
)


def minimal(rec: dict, outcome: str) -> dict:
    """Keep only the fields the original scoring code reads (plus the winning token's text,
    which is shown); a tie would need its tied IDs, and none occurs in the example."""
    if outcome == "first_token":
        if rec["argmax_tie_count"] != 1:
            sys.exit(f"{rec['id']}: tied winner; the minimal record would be incomplete")
        keep = (*FIRST_TOKEN_FIELDS, "winner_text")
    else:
        keep = GENERATE_FIELDS
    return {k: rec[k] for k in keep}


from policylens_showcase.metrics import study_a_summary, study_b_summary

MODELS = {
    # key: (registered_analysis folder, results archive, export prefix, display name)
    "qwen3-4b": ("qwen3-4b", "xm1b_stage1_qwen3-4b", "qwen3-4b", "Qwen3-4B"),
    "qwen3-8b": ("qwen3-8b", "xm1b_cloud_qwen3-8b_b32", "qwen3-8b", "Qwen3-8B"),
    "mistral-7b": ("mistral-7b", "xm1b_cloud_mistral-7b_b32", "mistral-7b", "Mistral-7B"),
}
# The registered outcome each headline number uses. Mistral-7B's strict first token is
# invalid on every prompt, so its order results rest on the registered secondary outcome.
REPORTED_OUTCOME = {
    "qwen3-4b": "strict_first_token",
    "qwen3-8b": "strict_first_token",
    "mistral-7b": "variant_first_token",
}
OUTCOME_TYPES = ("strict_first_token", "variant_first_token")
EXAMPLE_IDS = ("pos1-n2-r12-qX-oXY-p1-k0", "pos1-n2-r12-qX-oYX-p1-k0")
EXAMPLE_MATCH = "om-pos1-n2-r12-qX-oXY-p1-k0"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode(outcomes: dict[str, str | None]) -> str:
    return "".join(outcomes[i] or "-" for i in sorted(outcomes))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("deposit", type=Path)
    ap.add_argument("--force", action="store_true", help="overwrite existing outputs")
    args = ap.parse_args(argv)
    dep = args.deposit
    outs = {
        "outcomes": ROOT / "results" / "recorded_outcomes.json",
        "metrics": ROOT / "results" / "verified_metrics.json",
        "example": ROOT / "examples" / "worked_example.json",
    }
    if not args.force and (
        clash := [str(p.relative_to(ROOT)) for p in outs.values() if p.exists()]
    ):
        sys.exit(f"refusing to overwrite {clash}; pass --force")

    outcomes, metrics, sources = {}, {}, {}
    example_records: dict[str, dict] = {}
    for key, (folder, archive, prefix, display) in MODELS.items():
        outcomes[key], metrics[key] = {}, {"display_name": display}
        for study in ("A", "B"):
            rel = f"registered_analysis/{folder}/{study}_first_token.json"
            raw = (dep / rel).read_bytes()
            sources[rel] = sha256(raw)
            reg = json.loads(raw)
            outcomes[key][study] = {t: encode(reg["outcomes"][t]) for t in OUTCOME_TYPES}
            summarise = study_a_summary if study == "A" else study_b_summary
            metrics[key][study] = {
                "source": rel,
                "job_id": reg["job_id"],
                "model": reg["model"],
                "precision": reg["precision"],
                "batch_size": reg["batch_size"],
                "records": reg["records"],
                "by_outcome": {t: summarise(reg["results"][t]) for t in OUTCOME_TYPES},
            }
            if study == "A":
                ids = sorted(reg["outcomes"]["strict_first_token"])
                outcomes.setdefault("_ids", {})["A"] = hashlib.sha256(
                    "\n".join(ids).encode()
                ).hexdigest()
            else:
                ids = sorted(reg["outcomes"]["strict_first_token"])
                outcomes["_ids"]["B"] = hashlib.sha256("\n".join(ids).encode()).hexdigest()
        metrics[key]["reported_outcome"] = REPORTED_OUTCOME[key]
        metrics[key]["headline_outcome"] = "strict_first_token"

        # worked example: raw records of two Study A prompts, first token and generated
        zpath = dep / "results" / f"{archive}.results.zip"
        sources[f"results/{archive}.results.zip"] = sha256(zpath.read_bytes())
        with zipfile.ZipFile(zpath) as z:
            for outcome in ("first_token", "generate"):
                base = f"exports/{prefix}_xm1b_A_{outcome}"
                sci = json.loads(z.read(f"{base}/job_science.json"))
                s = sci["science"]
                recs = [
                    json.loads(x)
                    for x in z.read(f"{base}/predictions.jsonl").decode().splitlines()
                    if json.loads(x)["id"] in EXAMPLE_IDS
                ]
                if sorted(r["id"] for r in recs) != sorted(EXAMPLE_IDS):
                    sys.exit(f"{base}: example records missing")
                example_records.setdefault(key, {})[outcome] = {
                    "job_id": s["job_id"],
                    "scoring": {
                        "letter_ids": s["letters"],
                        "variant_ids": s.get("variant_ids", {}),
                        "max_new_tokens": (s["generation"] or {}).get("max_new_tokens", 0),
                        "channel": (s["generation"] or {}).get("channel", {"thinking": False}),
                    },
                    "records": [minimal(r, outcome) for r in sorted(recs, key=lambda r: r["id"])],
                }
        metrics[key]["vocab_size"] = json.loads(
            (dep / f"registered_analysis/{folder}/A_first_token.json").read_text()
        )["vocab_size"]
        for outcome in ("first_token", "generate"):
            example_records[key][outcome]["scoring"]["vocab_size"] = metrics[key]["vocab_size"]

    meta = {
        "release": "xm1b-v1.0.0",
        "release_commit": "4ff33f9d6dfe08988803a44098830c9ff3094391",
        "repository": "https://github.com/pm2m1/policylens",
        "sources_sha256": dict(sorted(sources.items())),
    }
    ids = outcomes.pop("_ids")
    outcomes_doc = {
        "description": (
            "Registered per-prompt first-token outcomes of the xm1b study, copied unchanged "
            "from the registered analysis files. One character per prompt, prompts in sorted "
            "ID order: E or F = the model's first token was that code letter under the "
            "outcome rule; '-' = invalid (no letter). Historical model outputs, not live "
            "inference. Distributed for verification only: no licence is granted for model "
            "outputs (see LICENSING.md)."
        ),
        **meta,
        "outcome_rules": {
            "strict_first_token": "registered headline: the unique full-vocabulary winner is "
            "exactly the verified letter token",
            "variant_first_token": "registered secondary: the unique winner is any frozen "
            "variant of the letter (for example the letter with a leading space)",
        },
        "ids_sha256": ids,
        "models": outcomes,
    }
    metrics_doc = {
        "description": (
            "Registered xm1b results, copied unchanged from the registered analysis files of "
            "release xm1b-v1.0.0. `python -m policylens_showcase verify` recomputes every "
            "value from results/recorded_outcomes.json with the original analysis code."
        ),
        **meta,
        "scale": {
            "checkpoints": 3,
            "planned_checkpoints": 14,
            "prompts": {"study_a": 2048, "study_b": 32768},
            "production_jobs": 12,
            "prediction_records": 135168,
            "registered_analysis_files": 18,
        },
        "datasets": {
            "study_a": {
                "design_version": "pos1",
                "seed": 20261219,
                "dataset_digest": "56a7eeb032e3cba521aeb17e442d664ea5e0d61db26598e2aaa516ba216cc019",
            },
            "study_b": {
                "design_version": "xm1b",
                "seed": 20261220,
                "dataset_digest": "5763b474f747b823b5987be84b3d983b0124fd0e5ae85ea299ba8c161d9aff46",
            },
        },
        "models": metrics,
    }
    example_doc = {
        "description": (
            "Recorded predictions for one Study A order comparison, for each of the three "
            "checkpoints: the first-token and generated-answer records of both prompts, reduced "
            "to the fields the original scoring code reads. Values are copied unchanged from "
            "the results archives of the original runs (CUDA float32, batch 32, greedy "
            "decoding, one NVIDIA A100-SXM4-80GB); other execution metadata is omitted. No "
            "licence is granted for model outputs (see LICENSING.md)."
        ),
        **meta,
        "study": "A",
        "match_id": EXAMPLE_MATCH,
        "prompt_ids": list(EXAMPLE_IDS),
        "selection_note": (
            "Illustrative, post-hoc selection: chosen after the results were known because all "
            "three configurations changed their answer between the two orders. Only 5 of the "
            "256 primary Study A comparisons have that property. It is not representative and "
            "was not randomly sampled; the registered aggregate estimates are the evidence."
        ),
        "models": example_records,
    }
    for name, doc in (
        ("outcomes", outcomes_doc),
        ("metrics", metrics_doc),
        ("example", example_doc),
    ):
        outs[name].parent.mkdir(parents=True, exist_ok=True)
        outs[name].write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        print(f"wrote {outs[name].relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
