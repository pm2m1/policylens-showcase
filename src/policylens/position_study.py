"""Fixed-request record-order study (design `pos1`): names, generation and dataset audit.

A NEW study motivated by the closed v2 pilot (it does not reopen v2). The primary manipulation
swaps the two complete displayed record lines while the requested name, both records'
reports, the policy and the codebook stay fixed. Wording is the v2 template 1, rendered
read-only through `render.render`; v2 sources and runs are not modified.

Standard library only. Tokenizer-dependent eligibility lives in `position_tok`.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from policylens.artifacts import write_json, write_jsonl
from policylens.generate import NAME_POOL as V2_NAME_POOL
from policylens.oracle import reference_labels
from policylens.render import ParseError, leakage_problems, parse, render
from policylens.schema import NAME_RE, RESERVED_INITIALS, Case, Presentation

DESIGN_VERSION = "pos1"
ID_PREFIX = "pos1-"
TEMPLATE = 1
SEED = 20261219
N_PAIRS = 8
MIN_LEN, MAX_LEN = 4, 10
ORDERS = ("XY", "YX")
ROLES = ("X", "Y")
SPEC_PATH = Path(__file__).resolve().parents[2] / "docs" / "position_study" / "spec.json"
DATA_FILES = ("prompts.jsonl", "keys.jsonl", "order_matches.jsonl", "request_swaps.jsonl")

# Frozen candidate pool (plant names), fixed before any pos1 data or model output. Names from
# the v2 pool, reserved initials (A B E F N X Y) and words of the template text are removed
# by the lexical rule below, not by hand.
CANDIDATE_POOL = (
    "Calla", "Camphor", "Canna", "Caraway", "Cardamom", "Carob", "Cashew", "Cassia", "Catnip",
    "Cattail", "Chervil", "Chicory", "Cilantro", "Citron", "Clematis", "Clove", "Columbine",
    "Coriander", "Cosmos", "Cowslip", "Crocus", "Cumin", "Currant", "Daffodil", "Delphinium",
    "Dittany", "Gentian", "Geranium", "Gladiolus", "Gorse", "Guava", "Heliotrope", "Hemlock",
    "Hollyhock", "Hosta", "Hyacinth", "Hydrangea", "Hyssop", "Indigo", "Jojoba", "Jonquil",
    "Kudzu", "Larkspur", "Lemongrass", "Lentil", "Lichen", "Lovage", "Lupine", "Mallow",
    "Mango", "Mangrove", "Marjoram", "Medlar", "Melon", "Mugwort", "Mustard", "Okra",
    "Oleander", "Oregano", "Osier", "Pansy", "Papaya", "Parsley", "Parsnip", "Persimmon",
    "Petunia", "Pistachio", "Plantain", "Pomelo", "Poppy", "Privet", "Pumpkin", "Quinoa",
    "Radish", "Ragweed", "Raspberry", "Rhubarb", "Rosemary", "Rutabaga", "Saffron", "Sedge",
    "Senna", "Sesame", "Snowdrop", "Sorghum", "Spinach", "Sunflower", "Tansy", "Taro",
    "Tarragon", "Thyme", "Trillium", "Turmeric", "Turnip", "Vanilla", "Vetch", "Viburnum",
    "Woodbine", "Wormwood", "Zelkova",
    # deliberately included so the lexical rule is exercised (each must be rejected):
    "Cedar", "Poplar", "Acacia", "Yarrow", "Foxglove", "Policy", "Sweet-pea", "Ox",
)  # fmt: skip

TEMPLATE_WORDS = frozenset(
    {"This", "Reports", "The", "Policy", "Codebook", "Give", "Answer", "Record", "YES", "NO"}
)


def pool_sha256() -> str:
    return hashlib.sha256("\n".join(CANDIDATE_POOL).encode()).hexdigest()


def lexical_reason(name: str) -> str | None:
    """Why a candidate fails the lexical rule, or None when it passes."""
    if not NAME_RE.fullmatch(name):
        return "not one capitalised alphabetic word"
    if not MIN_LEN <= len(name) <= MAX_LEN:
        return f"length outside {MIN_LEN}-{MAX_LEN}"
    if name[0] in RESERVED_INITIALS:
        return "reserved initial"
    if name in V2_NAME_POOL:
        return "used by the v2 design"
    if name in TEMPLATE_WORDS:
        return "word of the template text"
    if CANDIDATE_POOL.count(name) != 1:
        return "duplicate candidate"
    return None


def rank_key(name: str, seed: int = SEED) -> str:
    return hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()


def pair_names(signatures: dict[str, tuple], seed: int = SEED, n_pairs: int = N_PAIRS):
    """Deterministic pairing: walk names in stable hash rank; pair each unpaired name with
    the next unpaired name of IDENTICAL contextual token signature and a different initial.
    Returns (pairs, counts). Raises when fewer than n_pairs pairs exist."""
    ranked = sorted(signatures, key=lambda n: rank_key(n, seed))
    used, pairs = set(), []
    for i, a in enumerate(ranked):
        if a in used:
            continue
        for b in ranked[i + 1 :]:
            if b not in used and signatures[b] == signatures[a] and b[0] != a[0]:
                used |= {a, b}
                pairs.append((a, b))
                break
        if len(pairs) == n_pairs:
            break
    counts = {
        "eligible_names": len(signatures),
        "signature_groups": {
            json.dumps(list(k)): v for k, v in sorted(Counter(signatures.values()).items())
        },
        "pairs_formed": len(pairs),
    }
    if len(pairs) < n_pairs:
        raise SystemExit(f"only {len(pairs)} eligible name pairs; need {n_pairs}: {counts}")
    return pairs, counts


# ---------------------------------------------------------------- generation


def pattern_reports(pattern: int) -> tuple[tuple[str, str], tuple[str, str]]:
    """Bits (x_r1, x_r2, y_r1, y_r2), most significant first; YES = 1."""
    bits = [(pattern >> s) & 1 for s in (3, 2, 1, 0)]
    word = ("NO", "YES")
    return (word[bits[0]], word[bits[1]]), (word[bits[2]], word[bits[3]])


def view_id(pair: int, pattern: int, requested: str, order: str, policy: int, codebook: int):
    return f"{ID_PREFIX}n{pair}-r{pattern:02d}-q{requested}-o{order}-p{policy}-k{codebook}"


def build(selection: dict) -> tuple[list[dict], list[dict]]:
    pairs = selection["pairs"]
    if len(pairs) != N_PAIRS or len({n for p in pairs for n in p}) != 2 * N_PAIRS:
        raise SystemExit("selection must hold 8 pairs of 16 distinct names")
    keys, prompts = [], []
    for j, (x_name, y_name) in enumerate(pairs):
        for pattern, req, order, pol, cb in product(range(16), ROLES, ORDERS, (0, 1), (0, 1)):
            xr, yr = pattern_reports(pattern)
            case = Case(x_reports=xr, y_reports=yr, requested=req, policy=pol, codebook=cb)
            pres = Presentation(x_name=x_name, y_name=y_name, template=TEMPLATE, order=order)
            text = render(case, pres)
            lab = reference_labels(case)
            dx, dy = int(xr[0] != xr[1]), int(yr[0] != yr[1])
            pid = view_id(j, pattern, req, order, pol, cb)
            keys.append({
                "id": pid,
                "design_version": DESIGN_VERSION,
                "split": "pilot",
                "name_pair": j,
                "pattern": pattern,
                "case": case.to_dict(),
                "presentation": pres.to_dict(),
                "labels": {"d": lab.d, "queue": lab.queue, "token": lab.token},
                "descriptors": {
                    "dx": dx,
                    "dy": dy,
                    "same_status": dx == dy,
                    "identical_reports": xr == yr,
                    "requested_first": (order == "XY") == (req == "X"),
                    "primary": pol == 1 and dx == dy,
                },
                "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
            })  # fmt: skip
            prompts.append({"id": pid, "design_version": DESIGN_VERSION, "prompt": text})
    return keys, prompts


def matches(keys: list[dict]) -> tuple[list[dict], list[dict]]:
    """Order matches (fixed request, both orders) and request swaps (fixed order, both
    requests), each oriented requested-first -> requested-second."""
    by = {
        (k["name_pair"], k["pattern"], k["case"]["requested"], k["presentation"]["order"],
         k["case"]["policy"], k["case"]["codebook"]): k
        for k in keys
    }  # fmt: skip
    order_rows, swap_rows = [], []
    for (j, pat, req, order, pol, cb), k in sorted(by.items()):
        d = k["descriptors"]
        common = {"name_pair": j, "pattern": pat, "policy": pol, "codebook": cb,
                  "same_status": d["same_status"], "identical_reports": d["identical_reports"],
                  "primary": d["primary"]}  # fmt: skip
        if d["requested_first"]:
            other = by[(j, pat, req, "YX" if order == "XY" else "XY", pol, cb)]
            if k["labels"] != other["labels"]:
                raise SystemExit("an order swap changed the reference answer")
            order_rows.append({**common, "match_id": f"om-{k['id']}", "requested_role": req,
                               "first": k["id"], "second": other["id"],
                               "true_queue": k["labels"]["queue"]})  # fmt: skip
            swapped = by[(j, pat, "Y" if req == "X" else "X", order, pol, cb)]
            swap_rows.append({**common, "swap_id": f"rs-{k['id']}", "order": order,
                              "first": k["id"], "second": swapped["id"],
                              "true_queue_first": k["labels"]["queue"],
                              "true_queue_second": swapped["labels"]["queue"]})  # fmt: skip
    return order_rows, swap_rows


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_dataset(selection_path: Path, out: Path) -> dict:
    if out.exists():
        raise SystemExit(f"{out} exists; generate into a NEW directory")
    selection = json.loads(selection_path.read_text())
    if selection.get("design_version") != DESIGN_VERSION or selection["seed"] != SEED:
        raise SystemExit("selection is not the frozen pos1 selection")
    if selection["pool_sha256"] != pool_sha256():
        raise SystemExit("candidate pool changed since the selection")
    keys, prompts = build(selection)
    order_rows, swap_rows = matches(keys)
    out.mkdir(parents=True)
    write_jsonl(out / "prompts.jsonl", prompts)
    write_jsonl(out / "keys.jsonl", keys)
    write_jsonl(out / "order_matches.jsonl", order_rows)
    write_jsonl(out / "request_swaps.jsonl", swap_rows)
    files = {n: file_sha(out / n) for n in DATA_FILES}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    manifest = {
        "design_version": DESIGN_VERSION,
        "split": "pilot",
        "seed": SEED,
        "selection_sha256": file_sha(selection_path),
        "files_sha256": files,
        "dataset_digest": digest,
        "counts": {
            "prompts": len(prompts),
            "order_matches": len(order_rows),
            "request_swaps": len(swap_rows),
        },  # fmt: skip
    }
    write_json(out / "manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------- audit (pure; on copies)


def load(run: Path) -> dict:
    def rows(name):
        return [json.loads(x) for x in (run / name).read_text().splitlines()]

    return {
        "keys": {k["id"]: k for k in rows("keys.jsonl")},
        "text": {p["id"]: p["prompt"] for p in rows("prompts.jsonl")},
        "order": rows("order_matches.jsonl"),
        "swaps": rows("request_swaps.jsonl"),
        "manifest": json.loads((run / "manifest.json").read_text()),
    }


def _swap_records(text: str) -> str:
    lines = text.split("\n")
    i = next(n for n, ln in enumerate(lines) if ln.startswith("- "))
    lines[i], lines[i + 1] = lines[i + 1], lines[i]
    return "\n".join(lines)


def _text_label(text: str, key: dict) -> str | None:
    """Reference token recovered from the prompt text alone (None when it does not parse)."""
    try:
        parsed = parse(text)
    except ParseError:
        return None
    if parsed.template != TEMPLATE:
        return None
    return reference_labels(parsed.to_case(key["presentation"]["x_name"])).token


def audit(run: Path) -> dict:
    d = load(run)
    keys, text = d["keys"], d["text"]
    checks: dict[str, bool] = {}
    files = {n: file_sha(run / n) for n in DATA_FILES}
    checks["file_hashes_match_manifest"] = files == d["manifest"]["files_sha256"]
    checks["2048_unique_ids_and_prompts"] = len(keys) == 2048 == len(set(text.values()))
    checks["ids_joined"] = set(keys) == set(text)
    checks["prompt_hashes"] = all(
        hashlib.sha256(text[i].encode()).hexdigest() == k["prompt_sha256"] for i, k in keys.items()
    )
    checks["no_leakage"] = all(
        not leakage_problems(t) and ID_PREFIX not in t and "pos1" not in t for t in text.values()
    )
    checks["template_1_and_labels_from_text"] = all(
        _text_label(t, keys[i]) == keys[i]["labels"]["token"] for i, t in text.items()
    )
    names = {k["presentation"][f] for k in keys.values() for f in ("x_name", "y_name")}
    checks["16_fresh_names_disjoint_from_v2"] = len(names) == 16 and not names & set(V2_NAME_POOL)
    factor = Counter(
        (k["name_pair"], k["pattern"], k["case"]["requested"], k["presentation"]["order"],
         k["case"]["policy"], k["case"]["codebook"]) for k in keys.values()
    )  # fmt: skip
    checks["full_crossing_within_every_pair"] = len(factor) == 2048 and set(factor.values()) == {1}
    checks["1024_order_matches_1024_request_swaps"] = len(d["order"]) == len(d["swaps"]) == 1024
    ok_swap = True
    for m in d["order"]:
        a, b = keys[m["first"]], keys[m["second"]]
        ok_swap &= (
            text[m["first"]] != text[m["second"]]
            and _swap_records(text[m["first"]]) == text[m["second"]]
            and a["case"] == b["case"]
            and a["labels"] == b["labels"]
            and a["descriptors"]["requested_first"]
            and not b["descriptors"]["requested_first"]
        )
    checks["order_match_is_exactly_a_record_line_swap"] = ok_swap
    seen = Counter(frozenset((m["first"], m["second"])) for m in d["order"])
    checks["order_matches_unique_and_undirected_once"] = set(seen.values()) == {1}
    prim = [m for m in d["order"] if m["primary"]]
    per_pair = Counter(m["name_pair"] for m in prim)
    groups = {(m["name_pair"], m["pattern"], m["codebook"]) for m in prim}
    primary_prompts = {i for m in prim for i in (m["first"], m["second"])}
    checks["primary_512_prompts_256_matches_32_per_pair_128_groups"] = (
        len(primary_prompts) == 512 and len(prim) == 256 and set(per_pair.values()) == {32}
        and len(per_pair) == 8 and len(groups) == 128
    )  # fmt: skip
    checks["primary_half_identical_and_128_per_true_queue"] = (
        sum(m["identical_reports"] for m in prim) == 128
        and Counter(m["true_queue"] for m in prim) == {"A": 128, "B": 128}
        and all(m["policy"] == 1 for m in prim)
    )
    ctrl = [s for s in d["swaps"] if not s["same_status"]]
    checks["request_swap_controls_flip_truth"] = all(
        s["true_queue_first"] != s["true_queue_second"] for s in ctrl
    ) and all(
        s["true_queue_first"] == s["true_queue_second"] for s in d["swaps"] if s["same_status"]
    )
    counts = {
        "primary_prompts": len(primary_prompts),
        "primary_order_matches": len(prim),
        "primary_per_pair": dict(sorted(per_pair.items())),
        "primary_groups_of_four": len(groups),
        "primary_identical_reports": sum(m["identical_reports"] for m in prim),
        "primary_true_queue": dict(sorted(Counter(m["true_queue"] for m in prim).items())),
        "request_swap_controls": len(ctrl),
    }
    return {"checks": checks, "passed": all(checks.values()), "counts": counts}


def quartet_example(run: Path, pair: int = 0, pattern: int = 6, codebook: int = 0) -> list:
    """The four primary prompts of one (pair, pattern, P=1, K) group, for visual inspection."""
    d = load(run)
    out = []
    for req, order in product(ROLES, ORDERS):
        pid = view_id(pair, pattern, req, order, 1, codebook)
        out.append({"id": pid, "labels": d["keys"][pid]["labels"], "prompt": d["text"][pid]})
    return out


def groups_by(rows: list[dict], *fields: str) -> dict:
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[f] for f in fields)].append(r)
    return out
