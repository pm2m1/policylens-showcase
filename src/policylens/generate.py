"""Generate the counterbalanced pilot (design v2): 16 base problems x 32 views = 512 views.

Between-block attributes (fixed within a block): record names, first-report bits, wording
template, display order. Within-block factors (fully crossed, 2^5 = 32): X disagreement,
Y disagreement, requested record, policy, codebook. Every block is pilot material.

The 512 views are repeated views of 16 problems, not 512 independent observations.

Design v1 (commit a094476) used template = (pattern + j) mod 4 and order = j mod 2. That
made template parity = x XOR order, so template and requested display position predicted
the requested first report in 75% of views. v2 replaces the schedule (see block_design).
"""

from __future__ import annotations

import hashlib
from itertools import product
from pathlib import Path

from policylens import __version__
from policylens.artifacts import sha256_file, sha256_text, write_json, write_jsonl
from policylens.counterfactual import build_pairs
from policylens.diagnostics import build_diagnostics
from policylens.oracle import descriptors, reference_labels
from policylens.render import render
from policylens.schema import NO, ROLES, YES, Case, Presentation

DESIGN_VERSION = "v2"
ID_PREFIX = "pl2-"  # v1 used "pl-": prefixes keep IDs from different designs disjoint
SPLIT = "pilot"  # all blocks are pilot material; fresh dev/confirmation sets come later
VIEWS_PER_BLOCK = 32
BLOCK_MULTIPLE = 16  # smallest block count for which the visible features are a full factorial
DATA_FILES = (
    "prompts.jsonl",
    "keys.jsonl",
    "pairs.jsonl",
    "diagnostic_prompts.jsonl",
    "diagnostic_keys.jsonl",
    "diagnostic_pairs.jsonl",
)
ARTIFACTS = (*DATA_FILES, "manifest.json")

# Neutral plant names. None starts with A, B, E, F, N, X or Y (queue, code, role, YES/NO letters).
NAME_POOL = (
    "Cedar", "Cypress", "Chestnut", "Catalpa", "Cottonwood", "Camellia", "Clover", "Cherry",
    "Dogwood", "Dahlia", "Daisy", "Damson", "Ginkgo", "Gardenia", "Ginger", "Goldenrod",
    "Hazel", "Hawthorn", "Hickory", "Holly", "Hornbeam", "Heather", "Hibiscus", "Ironwood",
    "Iris", "Ivy", "Juniper", "Jacaranda", "Jasmine", "Kapok", "Kumquat", "Larch", "Laurel",
    "Linden", "Locust", "Lilac", "Lotus", "Lavender", "Maple", "Magnolia", "Mahogany",
    "Mulberry", "Myrtle", "Mimosa", "Marigold", "Oak", "Olive", "Orchid", "Pine", "Poplar",
    "Pecan", "Peony", "Primrose", "Quince", "Rowan", "Redwood", "Rosewood", "Spruce", "Sequoia",
    "Sycamore", "Sassafras", "Sumac", "Sorrel", "Teak", "Tamarack", "Tupelo", "Tulip", "Thistle",
    "Violet", "Verbena", "Walnut", "Willow", "Wisteria", "Zinnia",
)  # fmt: skip


def bit_report(bit: int) -> str:
    return YES if bit else NO  # YES = 1


def block_design(block: int) -> dict:
    """Deterministic between-block attributes (design v2).

    First-report bits follow the brief: x = b mod 2, y = floor(b/2) mod 2. With j = b // 4,
    template = 2 * (((j // 2) mod 2) XOR y) + (j mod 2) and order = x XOR y XOR (j mod 2).
    Within every 16 consecutive blocks, each template shows each of the four DISPLAYED
    first-report patterns exactly once. The visible features (template, displayed first
    reports, requested position, each displayed record's disagreement, policy, codebook) then
    form a full factorial, so no lookup on them can recover the requested first report.
    """
    x, y, j = block % 2, (block // 2) % 2, block // 4
    return {
        "x_first": x,
        "y_first": y,
        "template": 2 * (((j // 2) % 2) ^ y) + j % 2,
        "order": ("XY", "YX")[x ^ y ^ (j % 2)],
    }


def choose_names(seed: int, blocks: int) -> list[tuple[str, str]]:
    """Distinct names per block. Ordering by SHA-256 keeps it stable across Python versions."""
    if 2 * blocks > len(NAME_POOL):
        raise ValueError(f"{blocks} blocks need {2 * blocks} names; pool has {len(NAME_POOL)}")
    ranked = sorted(NAME_POOL, key=lambda n: hashlib.sha256(f"{seed}:{n}".encode()).hexdigest())
    return [(ranked[2 * b], ranked[2 * b + 1]) for b in range(blocks)]


def view_id(seed: int, block: int, index: int) -> str:
    """Opaque, versioned ID: carries no label information, never placed in a prompt."""
    text = f"policylens/{DESIGN_VERSION}/seed={seed}/block={block}/view={index}"
    return ID_PREFIX + hashlib.sha256(text.encode()).hexdigest()[:12]


def block_cases(block: int) -> list[Case]:
    """The 32 crossed views of one block, in a fixed factor order."""
    design = block_design(block)
    cases = []
    for dx, dy, requested, policy, codebook in product((0, 1), (0, 1), ROLES, (0, 1), (0, 1)):
        x0, y0 = design["x_first"], design["y_first"]
        cases.append(
            Case(
                x_reports=(bit_report(x0), bit_report(x0 ^ dx)),
                y_reports=(bit_report(y0), bit_report(y0 ^ dy)),
                requested=requested,
                policy=policy,
                codebook=codebook,
            )
        )
    return cases


def key_row(view: str, block: int, case: Case, pres: Presentation, prompt: str) -> dict:
    """One answer-key row. The prompt hash binds the key to the exact rendered text."""
    return {
        "id": view,
        "design_version": DESIGN_VERSION,
        "block": block,
        "split": SPLIT,
        "case": case.to_dict(),
        "presentation": pres.to_dict(),
        "labels": reference_labels(case).to_dict(),
        "descriptors": descriptors(case),
        "prompt_sha256": sha256_text(prompt),
    }


def build_rows(seed: int, blocks: int) -> list[tuple[dict, str]]:
    """(key row, prompt) for every primary view, in block/factor order."""
    if type(blocks) is not int or blocks <= 0 or blocks % BLOCK_MULTIPLE:
        raise ValueError(f"blocks must be a positive multiple of {BLOCK_MULTIPLE}, got {blocks}")
    rows = []
    for block, (x_name, y_name) in enumerate(choose_names(seed, blocks)):
        design = block_design(block)
        pres = Presentation(x_name, y_name, design["template"], design["order"])
        for index, case in enumerate(block_cases(block)):
            prompt = render(case, pres)
            rows.append((key_row(view_id(seed, block, index), block, case, pres, prompt), prompt))
    if len({key["id"] for key, _ in rows}) != len(rows):
        raise RuntimeError("view ID collision")
    return rows


def prompt_row(key: dict, prompt: str) -> dict:
    return {"id": key["id"], "design_version": DESIGN_VERSION, "prompt": prompt}


def run_digest(files: dict[str, dict]) -> str:
    """One hash over every data file's hash: identifies the whole run."""
    text = "".join(f"{name}:{entry['sha256']}\n" for name, entry in sorted(files.items()))
    return sha256_text(text)


def write_run(out: Path, seed: int, blocks: int, overwrite: bool = False) -> dict:
    """Write primary and diagnostic prompts, keys and pairs, bound by one manifest."""
    out.mkdir(parents=True, exist_ok=True)
    existing = [name for name in (*ARTIFACTS, "audit.json") if (out / name).exists()]
    if existing and not overwrite:
        raise FileExistsError(f"{out} already contains {existing}; pass --overwrite to replace")
    rows = sorted(build_rows(seed, blocks), key=lambda row: row[0]["id"])  # ID order hides factors
    keys = [key for key, _ in rows]
    diag_keys, diag_prompts, diag_pairs = build_diagnostics(keys, seed, DESIGN_VERSION, key_row)
    files = {
        "prompts.jsonl": [prompt_row(key, prompt) for key, prompt in rows],
        "keys.jsonl": keys,
        "pairs.jsonl": build_pairs(keys, DESIGN_VERSION),
        "diagnostic_prompts.jsonl": [
            prompt_row(k, p) for k, p in zip(diag_keys, diag_prompts, strict=True)
        ],
        "diagnostic_keys.jsonl": diag_keys,
        "diagnostic_pairs.jsonl": diag_pairs,
    }
    for name, content in files.items():
        write_jsonl(out / name, content)
    if (out / "audit.json").exists():
        (out / "audit.json").unlink()  # a stale audit must not sit beside new artifacts
    entries = {
        name: {"sha256": sha256_file(out / name), "rows": len(content)}
        for name, content in files.items()
    }
    manifest = {
        "generator": f"policylens {__version__}",
        "design_version": DESIGN_VERSION,
        "seed": seed,
        "blocks": blocks,
        "views": len(rows),
        "files": entries,
        "run_digest": run_digest(entries),
    }
    write_json(out / "manifest.json", manifest)
    return manifest
