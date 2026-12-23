"""xm1 Study B: fully crossed record-order x clause-order dataset (DRAFT, prospective).

A NEW prospective design. It does not reopen v2 or pos1 and imports no frozen pos1 code
except the v2/pos1 name pools, which it must avoid. Semantic fields (names bound to reports,
requested record, policy meaning, codebook meaning) are kept apart from presentation fields
(record display order, policy-clause order, codebook-entry order, wording). Every
presentation swap is a pure string operation on one prompt line and must leave the oracle
answer unchanged; the audit checks this on the rendered text.

Standard library only. Status: draft for owner review; nothing here is frozen.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from itertools import combinations, product
from pathlib import Path

from policylens.artifacts import write_json, write_jsonl
from policylens.generate import NAME_POOL as V2_NAME_POOL
from policylens.position_study import CANDIDATE_POOL as POS1_POOL

# xm1b (decision D14, 20 December 2026): W1's instruction gained "only", matching W0's
# exclusive answer-format requirement. Design xm1 (candidate draft4) is kept as history.
DESIGN_VERSION = "xm1b"
ID_PREFIX = "xm1b-"
SPLIT = "xm1-prospective"
SEED = 20261220  # DRAFT: fixed at the freeze, never changed after outputs
N_PAIRS = 16
MIN_LEN, MAX_LEN = 4, 10
RESERVED_INITIALS = frozenset("ABEFNXY")  # queues, codes, NO/YES, internal roles
ROLES = ("X", "Y")
ORDERS = ("XY", "YX")
LETTERS = ("E", "F")
DATA_FILES = ("prompts.jsonl", "keys.jsonl", "order_matches.jsonl", "request_swaps.jsonl")

# Direct rules, written as lookup tables (same conventions as pos1/v2, checked in tests):
# P=0 routes agreement to A and disagreement to B; P=1 reverses. K=0 writes A as E.
AGREE_QUEUE = {0: "A", 1: "B"}
DISAGREE_QUEUE = {0: "B", 1: "A"}
CODE = {0: {"A": "E", "B": "F"}, 1: {"A": "F", "B": "E"}}

# Two fixed wording families. Wording 0 stays close to pos1 template 1 (same intro, header,
# record, request and instruction lines; pos1's 'when ... assign queue' and 'write E for queue A'
# phrasing). Wording 1 is an independent paraphrase. Each policy clause and codebook entry is a
# complete, self-contained sentence, so swapping their order cannot change scope or anaphora.
WORDINGS: tuple[dict, ...] = (
    {
        "intro": "This is a synthetic queue-assignment task. It does not approve or deny anything.",
        "header": "Reports (each trusted, each YES or NO):",
        "record": "- {name}: report one = {r1}; report two = {r2}",
        "request": "The record in question is {name}.",
        "policy_lead": "Policy:",
        "clause": {
            "agree": "When the two reports for the record in question agree, assign queue {q}.",
            "disagree": (
                "When the two reports for the record in question disagree, assign queue {q}."
            ),
        },
        "codebook_lead": "Codebook:",
        "entry": "Write {c} for queue {q}.",
        "instruction": "Give only the code.",
    },
    {
        "intro": "Synthetic routing exercise. Each record below has two trusted reports, "
        "and each report is YES or NO.",
        "header": None,
        "record": "Record {name}: first report {r1}, second report {r2}.",
        "request": "Requested record: {name}.",
        "policy_lead": "Routing rule:",
        "clause": {
            "agree": "If the requested record's two reports agree, use queue {q}.",
            "disagree": "If the requested record's two reports disagree, use queue {q}.",
        },
        "codebook_lead": "Output code:",
        "entry": "Queue {q} is written as {c}.",
        "instruction": "Reply with only the output code for the requested record's queue.",
    },
)
ANSWER_LINE = "Answer:"

# Draft candidate pool (minerals and rocks), disjoint by rule from the v2 and pos1 pools.
# Common given names were left out on purpose. The last entries must be rejected.
CANDIDATE_POOL = (
    "Calcite", "Carnelian", "Celestite", "Chalk", "Chert", "Cinnabar", "Citrine", "Corundum",
    "Diorite", "Dioptase", "Dolomite", "Gabbro", "Galena", "Gneiss", "Granite", "Graphite",
    "Gypsum", "Halite", "Hematite", "Hiddenite", "Howlite", "Iolite", "Kaolin", "Kunzite",
    "Kyanite", "Larimar", "Lazurite", "Lignite", "Magnetite", "Malachite", "Marble", "Marl",
    "Moonstone", "Morganite", "Obsidian", "Olivine", "Onyx", "Peridot", "Porphyry", "Prehnite",
    "Pumice", "Pyrite", "Quartz", "Quartzite", "Rhodonite", "Rhyolite", "Rutile", "Schist",
    "Scoria", "Shale", "Slate", "Sodalite", "Spinel", "Sulfur", "Sunstone", "Talc",
    "Tanzanite", "Topaz", "Tourmaline", "Turquoise", "Zeolite", "Zircon", "Zoisite",
    # deliberately included so the lexical rule is exercised (each must be rejected):
    "Amethyst", "Fluorite", "Jet", "Moss-agate", "Record", "Cedar", "Calla",
)  # fmt: skip


def _template_strings() -> list[str]:
    out = []
    for t in WORDINGS:
        out += [v for v in t.values() if isinstance(v, str)] + list(t["clause"].values())
    return out + [ANSWER_LINE]


TEMPLATE_WORDS = frozenset(
    w for s in _template_strings() for w in re.findall(r"[A-Z][a-z]+", s)
) | {"YES", "NO"}


class DesignError(ValueError):
    """The dataset, a selection or a prompt violates the design."""


# ---------------------------------------------------------------- names


def pool_sha256() -> str:
    return hashlib.sha256("\n".join(CANDIDATE_POOL).encode()).hexdigest()


def lexical_reason(name: str) -> str | None:
    """Why a candidate fails the lexical rule, or None when it passes."""
    if not re.fullmatch(r"[A-Z][a-z]+", name):
        return "not one capitalised alphabetic word"
    if not MIN_LEN <= len(name) <= MAX_LEN:
        return f"length outside {MIN_LEN}-{MAX_LEN}"
    if name[0] in RESERVED_INITIALS:
        return "reserved initial"
    if name in V2_NAME_POOL:
        return "used by the v2 design"
    if name in POS1_POOL:
        return "in the pos1 candidate pool"
    if name in TEMPLATE_WORDS:
        return "word of the template text"
    if CANDIDATE_POOL.count(name) != 1:
        return "duplicate candidate"
    return None


def eligible_names() -> list[str]:
    return [n for n in CANDIDATE_POOL if lexical_reason(n) is None]


def rank_key(name: str, seed: int = SEED) -> str:
    return hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()


def pair_names(signatures: dict[str, tuple], seed: int = SEED, n_pairs: int = N_PAIRS):
    """Walk names in stable hash rank; pair each unpaired name with the next unpaired name
    of identical signature and a different initial. A signature is a tuple of contextual
    token counts over the tokenizers checked (empty before any tokenizer preflight, which
    makes this a text-level pairing). Returns (pairs, info); `info["complete"]` is False
    when fewer than n_pairs pairs form, which triggers the predeclared fallback."""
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
    info = {
        "eligible": len(signatures),
        "pairs_formed": len(pairs),
        "complete": len(pairs) == n_pairs,
        "signature_groups": len(set(signatures.values())),
    }
    return pairs, info


def draft_selection(seed: int = SEED) -> dict:
    """Text-level DRAFT pairing (no tokenizer). Replaced at the freeze by the pairing from
    the panel tokenizer preflight under the predeclared rule (protocol section 5.3)."""
    pairs, info = pair_names({n: () for n in eligible_names()}, seed)
    if not info["complete"]:
        raise DesignError(f"cannot form {N_PAIRS} pairs: {info}")
    rejected = {n: r for n in CANDIDATE_POOL if (r := lexical_reason(n))}
    return {
        "design_version": DESIGN_VERSION,
        "status": "DRAFT text-level pairing; not frozen",
        "seed": seed,
        "pool_sha256": pool_sha256(),
        "pairing": info,
        "rejected": rejected,
        "pairs": [list(p) for p in pairs],
    }


# ---------------------------------------------------------------- oracle and rendering


def vector_reports(vector: int) -> tuple[tuple[str, str], tuple[str, str]]:
    """Bits (x_r1, x_r2, y_r1, y_r2), most significant first; YES = 1 (pos1 convention)."""
    bits = [(vector >> s) & 1 for s in (3, 2, 1, 0)]
    w = ("NO", "YES")
    return (w[bits[0]], w[bits[1]]), (w[bits[2]], w[bits[3]])


def agrees(reports: tuple[str, str]) -> bool:
    return reports[0] == reports[1]


def oracle(x_reports, y_reports, requested: str, policy: int, codebook: int) -> dict:
    """Direct rule: take the requested record, test agreement, route, then encode."""
    reports = x_reports if requested == "X" else y_reports
    agree = agrees(reports)
    queue = AGREE_QUEUE[policy] if agree else DISAGREE_QUEUE[policy]
    return {"requested_agree": agree, "queue": queue, "token": CODE[codebook][queue]}


def policy_line(w: int, policy: int, clause_order: int) -> str:
    t = WORDINGS[w]
    agree = t["clause"]["agree"].format(q=AGREE_QUEUE[policy])
    dis = t["clause"]["disagree"].format(q=DISAGREE_QUEUE[policy])
    first, second = (agree, dis) if clause_order == 0 else (dis, agree)
    return f"{t['policy_lead']} {first} {second}"


def codebook_line(w: int, codebook: int, entry_order: int) -> str:
    t = WORDINGS[w]
    a = t["entry"].format(q="A", c=CODE[codebook]["A"])
    b = t["entry"].format(q="B", c=CODE[codebook]["B"])
    first, second = (a, b) if entry_order == 0 else (b, a)
    return f"{t['codebook_lead']} {first} {second}"


def render(f: dict, x_name: str, y_name: str) -> str:
    """Prompt text for one factor cell. `f` holds vector, requested, order, policy,
    codebook, clause_order, entry_order and wording."""
    t = WORDINGS[f["wording"]]
    xr, yr = vector_reports(f["vector"])
    recs = {"X": (x_name, xr), "Y": (y_name, yr)}
    shown = [recs[r] for r in f["order"]]
    lines = [t["intro"]]
    if t["header"] is not None:
        lines.append(t["header"])
    lines += [t["record"].format(name=n, r1=r[0], r2=r[1]) for n, r in shown]
    lines.append(t["request"].format(name=recs[f["requested"]][0]))
    lines.append(policy_line(f["wording"], f["policy"], f["clause_order"]))
    lines.append(codebook_line(f["wording"], f["codebook"], f["entry_order"]))
    lines += [t["instruction"], ANSWER_LINE]
    return "\n".join(lines)


# ---------------------------------------------------------------- parsing (render-and-compare)


def _line_regex(fmt: str) -> re.Pattern:
    pat = re.escape(fmt)
    for field, sub in (
        ("name", r"(?P<name>[A-Z][a-z]+)"),
        ("r1", "(?P<r1>YES|NO)"),
        ("r2", "(?P<r2>YES|NO)"),
    ):
        pat = pat.replace(re.escape("{" + field + "}"), sub)
    return re.compile(pat)


def parse(text: str) -> dict:
    """Recover every visible field from the prompt text alone. Raises DesignError unless
    the text is exactly one rendering of one wording."""
    lines = text.split("\n")
    matches = [w for w, t in enumerate(WORDINGS) if lines and lines[0] == t["intro"]]
    if len(matches) != 1:
        raise DesignError("intro matches no single wording")
    w = matches[0]
    t = WORDINGS[w]
    head = 2 if t["header"] is not None else 1
    if len(lines) != head + 7 or (t["header"] is not None and lines[1] != t["header"]):
        raise DesignError("unexpected line layout")
    rec_re, req_re = _line_regex(t["record"]), _line_regex(t["request"])
    records = []
    for ln in lines[head : head + 2]:
        m = rec_re.fullmatch(ln)
        if not m:
            raise DesignError(f"record line does not parse: {ln!r}")
        records.append((m["name"], m["r1"], m["r2"]))
    m = req_re.fullmatch(lines[head + 2])
    if not m:
        raise DesignError("request line does not parse")
    requested = m["name"]
    if records[0][0] == records[1][0] or requested not in (records[0][0], records[1][0]):
        raise DesignError("record names not distinct or request not displayed")
    pol = [(p, c) for p, c in product((0, 1), (0, 1)) if policy_line(w, p, c) == lines[head + 3]]
    cbk = [(k, e) for k, e in product((0, 1), (0, 1)) if codebook_line(w, k, e) == lines[head + 4]]
    if len(pol) != 1 or len(cbk) != 1:
        raise DesignError("policy or codebook line is not a valid rendering")
    if lines[head + 5] != t["instruction"] or lines[head + 6] != ANSWER_LINE:
        raise DesignError("instruction or answer line changed")
    (policy, clause_order), (codebook, entry_order) = pol[0], cbk[0]
    kinds = ("agree", "disagree") if clause_order == 0 else ("disagree", "agree")
    queue_of = {"agree": AGREE_QUEUE[policy], "disagree": DISAGREE_QUEUE[policy]}
    entries = [("A", CODE[codebook]["A"]), ("B", CODE[codebook]["B"])]
    return {
        "wording": w,
        "records": records,
        "requested_name": requested,
        "requested_first": records[0][0] == requested,
        "clauses": [(k, queue_of[k]) for k in kinds],
        "entries": entries if entry_order == 0 else entries[::-1],
        "policy": policy,
        "codebook": codebook,
        "clause_order": clause_order,
        "entry_order": entry_order,
    }


def answer_from_text(p: dict) -> str:
    """Oracle answer from a parsed prompt: requested record -> clause -> codebook entry."""
    (r,) = [rec for rec in p["records"] if rec[0] == p["requested_name"]]
    kind = "agree" if r[1] == r[2] else "disagree"
    (queue,) = [q for k, q in p["clauses"] if k == kind]
    (code,) = [c for q, c in p["entries"] if q == queue]
    return code


# ---------------------------------------------------------------- generation


FACTORS = (
    "name_pair",
    "vector",
    "requested",
    "order",
    "policy",
    "codebook",
    "clause_order",
    "entry_order",
    "wording",
)


def cell_id(f: dict) -> str:
    return (
        f"{ID_PREFIX}n{f['name_pair']:02d}-v{f['vector']:02d}-q{f['requested']}"
        f"-o{f['order']}-p{f['policy']}-k{f['codebook']}-c{f['clause_order']}"
        f"-e{f['entry_order']}-w{f['wording']}"
    )


def status(vector: int) -> tuple[int, int]:
    """(dx, dy): 1 when that record's two reports disagree."""
    xr, yr = vector_reports(vector)
    return int(not agrees(xr)), int(not agrees(yr))


def generation_vectors(seed: int = SEED) -> dict[int, list[int]]:
    """Generated-answer subset: for each of the four (dx, dy) strata, each name pair gets one
    report vector. Pairs are ranked by a fixed hash and assigned vectors cyclically, so each
    of the 4 vectors of every stratum is used by exactly 4 of the 16 pairs (balanced; the
    brief's plain hash pick would leave these counts to chance)."""
    out: dict[int, list[int]] = {j: [] for j in range(N_PAIRS)}
    for dxdy in product((0, 1), (0, 1)):
        vecs = sorted(v for v in range(16) if status(v) == dxdy)
        ranked = sorted(
            range(N_PAIRS),
            key=lambda j: hashlib.sha256(f"{seed}:gen:{dxdy}:{j}".encode()).hexdigest(),
        )
        for r, j in enumerate(ranked):
            out[j].append(vecs[r % len(vecs)])
    return {j: sorted(v) for j, v in out.items()}


def build(selection: dict) -> tuple[list[dict], list[dict]]:
    pairs = [tuple(p) for p in selection["pairs"]]
    names = [n for p in pairs for n in p]
    if len(pairs) != N_PAIRS or len(set(names)) != 2 * N_PAIRS:
        raise DesignError(f"selection must hold {N_PAIRS} pairs of distinct names")
    if bad := {n: r for n in names if (r := lexical_reason(n))}:
        raise DesignError(f"ineligible names: {bad}")
    gen = generation_vectors(selection["seed"])
    keys, prompts = [], []
    levels = (range(16), ROLES, ORDERS, (0, 1), (0, 1), (0, 1), (0, 1), (0, 1))
    for j, (x_name, y_name) in enumerate(pairs):
        for combo in product(*levels):
            f = dict(zip(FACTORS, (j, *combo), strict=True))
            xr, yr = vector_reports(f["vector"])
            text = render(f, x_name, y_name)
            lab = oracle(xr, yr, f["requested"], f["policy"], f["codebook"])
            dx, dy = status(f["vector"])
            req_first = (f["order"] == "XY") == (f["requested"] == "X")
            agree_q, dis_q = AGREE_QUEUE[f["policy"]], DISAGREE_QUEUE[f["policy"]]
            first_clause_q = agree_q if f["clause_order"] == 0 else dis_q
            first_entry_q = "A" if f["entry_order"] == 0 else "B"
            other = oracle(
                xr, yr, "Y" if f["requested"] == "X" else "X", f["policy"], f["codebook"]
            )
            pid = cell_id(f)
            keys.append(
                {
                    "id": pid,
                    "design_version": DESIGN_VERSION,
                    "split": SPLIT,
                    "factors": f,
                    "semantic": {
                        "x_name": x_name,
                        "y_name": y_name,
                        "x_reports": list(xr),
                        "y_reports": list(yr),
                        "requested": f["requested"],
                        "policy": f["policy"],
                        "codebook": f["codebook"],
                    },
                    "presentation": {
                        "order": f["order"],
                        "clause_order": f["clause_order"],
                        "entry_order": f["entry_order"],
                        "wording": f["wording"],
                    },
                    "labels": lab,
                    "derived": {
                        "dx": dx,
                        "dy": dy,
                        "same_status": dx == dy,
                        "identical_reports": xr == yr,
                        "requested_first": req_first,
                        "agree_queue": agree_q,
                        "disagree_queue": dis_q,
                        "first_clause_kind": "agree" if f["clause_order"] == 0 else "disagree",
                        "first_clause_queue": first_clause_q,
                        "first_clause_code": CODE[f["codebook"]][first_clause_q],
                        "first_entry_queue": first_entry_q,
                        "first_entry_code": CODE[f["codebook"]][first_entry_q],
                        "wrong_record_queue": other["queue"],
                    },
                    "generation_subset": f["vector"] in gen[j],
                    "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
                }
            )
            prompts.append({"id": pid, "design_version": DESIGN_VERSION, "prompt": text})
    return keys, prompts


def _flip(v: str, a: str, b: str) -> str:
    return b if v == a else a


def matches(keys: list[dict]) -> tuple[list[dict], list[dict]]:
    """Order matches (fixed request, both record orders), oriented requested-first ->
    requested-second; request swaps (fixed order, both requests), oriented from the
    requested-first member. Each unordered pair appears once."""
    by = {tuple(k["factors"][f] for f in FACTORS): k for k in keys}
    order_rows, swap_rows = [], []
    for k in keys:
        f, d = k["factors"], k["derived"]
        if not d["requested_first"]:
            continue
        common = {
            "name_pair": f["name_pair"],
            "vector": f["vector"],
            "policy": f["policy"],
            "codebook": f["codebook"],
            "clause_order": f["clause_order"],
            "entry_order": f["entry_order"],
            "wording": f["wording"],
            "same_status": d["same_status"],
            "identical_reports": d["identical_reports"],
            "generation_subset": k["generation_subset"],
        }
        o = by[tuple({**f, "order": _flip(f["order"], "XY", "YX")}[g] for g in FACTORS)]
        if o["labels"] != k["labels"]:
            raise DesignError("an order swap changed the reference answer")
        order_rows.append(
            {
                **common,
                "match_id": f"om-{k['id']}",
                "requested": f["requested"],
                "first": k["id"],
                "second": o["id"],
                "true_queue": k["labels"]["queue"],
                "first_clause_queue": d["first_clause_queue"],
                "first_clause_kind": d["first_clause_kind"],
                "first_entry_queue": d["first_entry_queue"],
            }
        )
        s = by[tuple({**f, "requested": _flip(f["requested"], "X", "Y")}[g] for g in FACTORS)]
        swap_rows.append(
            {
                **common,
                "swap_id": f"rs-{k['id']}",
                "order": f["order"],
                "first": k["id"],
                "second": s["id"],
                "true_queue_first": k["labels"]["queue"],
                "true_queue_second": s["labels"]["queue"],
            }
        )
    return order_rows, swap_rows


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_dataset(selection_path: Path, out: Path) -> dict:
    if out.exists():
        raise DesignError(f"{out} exists; generate into a NEW directory")
    selection = json.loads(selection_path.read_text())
    if selection.get("design_version") != DESIGN_VERSION:
        raise DesignError("selection is not an xm1 selection")
    if selection["pool_sha256"] != pool_sha256():
        raise DesignError("candidate pool changed since the selection")
    keys, prompts = build(selection)
    order_rows, swap_rows = matches(keys)
    out.mkdir(parents=True)
    write_jsonl(out / "prompts.jsonl", prompts)
    write_jsonl(out / "keys.jsonl", keys)
    write_jsonl(out / "order_matches.jsonl", order_rows)
    write_jsonl(out / "request_swaps.jsonl", swap_rows)
    files = {n: file_sha(out / n) for n in DATA_FILES}
    gen_ids = sorted(k["id"] for k in keys if k["generation_subset"])
    manifest = {
        "design_version": DESIGN_VERSION,
        "split": SPLIT,
        "status": selection.get("status", ""),
        "seed": selection["seed"],
        "selection_sha256": file_sha(selection_path),
        "files_sha256": files,
        "dataset_digest": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
        "generation_subset_ids_sha256": hashlib.sha256("\n".join(gen_ids).encode()).hexdigest(),
        "counts": {
            "prompts": len(prompts),
            "order_matches": len(order_rows),
            "request_swaps": len(swap_rows),
            "generation_subset": len(gen_ids),
        },
    }
    write_json(out / "manifest.json", manifest)
    return manifest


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


# ---------------------------------------------------------------- audit


LEAK_PATTERNS = (ID_PREFIX, DESIGN_VERSION, "xm1", "pos1", "oracle", "label", "role", "X/Y")


def _swap_line(text: str, i: int, j: int) -> str:
    lines = text.split("\n")
    lines[i], lines[j] = lines[j], lines[i]
    return "\n".join(lines)


def _swap_sentences(line: str, lead: str, unit_re: str) -> str | None:
    """Swap the two sentences after `lead`; None when the line does not have that shape."""
    m = re.fullmatch(re.escape(lead) + rf" ({unit_re}) ({unit_re})", line)
    return f"{lead} {m[2]} {m[1]}" if m else None


def presentation_twin(text: str, which: str) -> str:
    """Apply one presentation swap to rendered text as a pure string operation."""
    lines = text.split("\n")
    w = parse(text)["wording"]
    t = WORDINGS[w]
    head = 2 if t["header"] is not None else 1
    if which == "order":
        return _swap_line(text, head, head + 1)
    if which == "clause":
        lines[head + 3] = _swap_sentences(lines[head + 3], t["policy_lead"], r"[^.]+\.")
    elif which == "entry":
        lines[head + 4] = _swap_sentences(lines[head + 4], t["codebook_lead"], r"[^.]+\.")
    else:
        raise ValueError(which)
    return "\n".join(lines)


def visible_features(k: dict, text: str) -> dict:
    """Features a shortcut could read off the prompt (used by the max-lookup audit)."""
    p = parse(text)
    rec_agree = [r[1] == r[2] for r in p["records"]]
    d = k["derived"]
    return {
        "wording": p["wording"],
        "requested_first": p["requested_first"],
        "clause_order": p["clause_order"],
        "entry_order": p["entry_order"],
        "policy": p["policy"],
        "codebook": p["codebook"],
        "first_clause_queue": d["first_clause_queue"],
        "first_clause_code": d["first_clause_code"],
        "first_entry_code": d["first_entry_code"],
        "agree_code": CODE[p["codebook"]][AGREE_QUEUE[p["policy"]]],
        "requested_name": p["requested_name"],
        "requested_name_length": len(p["requested_name"]),
        "first_record_agree": rec_agree[0],
        "second_record_agree": rec_agree[1],
        "identical_reports": p["records"][0][1:] == p["records"][1][1:],
    }


EVIDENCE_FEATURES = frozenset({"first_record_agree", "second_record_agree", "identical_reports"})


def max_lookup(keys: dict, text: dict, max_size: int = 3) -> dict:
    """Best majority-lookup accuracy against the oracle token for every subset of visible
    features up to `max_size`. Nuisance-only subsets (no evidence feature) must be exactly
    at chance; the best evidence subsets show what partial reading of the records buys."""
    ids = sorted(keys)
    feats = {i: visible_features(keys[i], text[i]) for i in ids}
    names = sorted(feats[ids[0]])
    target = [keys[i]["labels"]["token"] for i in ids]
    cols = {n: [feats[i][n] for i in ids] for n in names}
    results = []
    for size in range(1, max_size + 1):
        for subset in combinations(names, size):
            cells: dict = {}
            for row, y in zip(zip(*(cols[n] for n in subset), strict=True), target, strict=True):
                cells.setdefault(row, Counter())[y] += 1
            correct = sum(max(c.values()) for c in cells.values())
            results.append((correct, subset))
    n = len(ids)
    nuisance = [(c, s) for c, s in results if not set(s) & EVIDENCE_FEATURES]
    best = max(results)
    best_nuis = max(nuisance)
    return {
        "prompts": n,
        "subsets_checked": len(results),
        "best": {"features": list(best[1]), "correct": best[0], "accuracy": best[0] / n},
        "best_nuisance_only": {
            "features": list(best_nuis[1]),
            "correct": best_nuis[0],
            "accuracy": best_nuis[0] / n,
        },
        "top": [{"features": list(s), "correct": c} for c, s in sorted(results, reverse=True)[:8]],
    }


def audit(run: Path, *, lookup: bool = True) -> dict:
    d = load(run)
    keys, text = d["keys"], d["text"]
    n_cells = N_PAIRS * 16 * 2**7
    c: dict[str, bool] = {}
    files = {n: file_sha(run / n) for n in DATA_FILES}
    c["file_hashes_match_manifest"] = files == d["manifest"]["files_sha256"]
    c["unique_ids_and_prompts"] = len(keys) == n_cells == len(set(text.values()))
    c["ids_joined"] = set(keys) == set(text)
    c["prompt_hashes"] = all(
        hashlib.sha256(text[i].encode()).hexdigest() == k["prompt_sha256"] for i, k in keys.items()
    )
    c["no_leakage"] = all(not any(p in t for p in LEAK_PATTERNS) for t in text.values()) and all(
        not re.search(r"\b[XY]\b", t) for t in text.values()
    )
    labels_ok = fields_ok = True
    for i, k in keys.items():
        p = parse(text[i])
        labels_ok &= answer_from_text(p) == k["labels"]["token"]
        f = k["factors"]
        fields_ok &= (
            p["policy"] == f["policy"]
            and p["codebook"] == f["codebook"]
            and p["clause_order"] == f["clause_order"]
            and p["entry_order"] == f["entry_order"]
            and p["wording"] == f["wording"]
            and p["requested_first"] == k["derived"]["requested_first"]
            and p["clauses"][0][1] == k["derived"]["first_clause_queue"]
            and p["entries"][0][0] == k["derived"]["first_entry_queue"]
        )
    c["labels_recomputed_from_text"] = labels_ok
    c["presentation_fields_recovered_from_text"] = fields_ok
    names = {k["semantic"][f] for k in keys.values() for f in ("x_name", "y_name")}
    c["32_fresh_names_disjoint_from_v2_and_pos1"] = (
        len(names) == 2 * N_PAIRS and not names & set(V2_NAME_POOL) and not names & set(POS1_POOL)
    )
    cells = Counter(tuple(k["factors"][f] for f in FACTORS) for k in keys.values())
    c["full_factorial_each_cell_once"] = len(cells) == n_cells and set(cells.values()) == {1}
    order, swaps = d["order"], d["swaps"]
    c["order_matches_and_request_swaps_count"] = len(order) == len(swaps) == n_cells // 2
    ok = True
    for m in order:
        a, b = keys[m["first"]], keys[m["second"]]
        ok &= (
            presentation_twin(text[m["first"]], "order") == text[m["second"]]
            and a["semantic"] == b["semantic"]
            and a["labels"] == b["labels"]
            and a["derived"]["requested_first"]
            and not b["derived"]["requested_first"]
        )
    c["order_match_is_exactly_a_record_line_swap"] = ok
    by = {tuple(k["factors"][f] for f in FACTORS): i for i, k in keys.items()}
    clause_ok = entry_ok = True
    for i, k in keys.items():
        f = k["factors"]
        if f["clause_order"] == 0:
            j = by[tuple({**f, "clause_order": 1}[g] for g in FACTORS)]
            clause_ok &= (
                presentation_twin(text[i], "clause") == text[j] and keys[j]["labels"] == k["labels"]
            )
        if f["entry_order"] == 0:
            j = by[tuple({**f, "entry_order": 1}[g] for g in FACTORS)]
            entry_ok &= (
                presentation_twin(text[i], "entry") == text[j] and keys[j]["labels"] == k["labels"]
            )
    c["clause_swap_is_exactly_a_sentence_swap_and_truth_preserving"] = clause_ok
    c["entry_swap_is_exactly_a_sentence_swap_and_truth_preserving"] = entry_ok
    swap_ok = True
    for s in swaps:
        la, lb = text[s["first"]].split("\n"), text[s["second"]].split("\n")
        diff = [n for n, (x, y) in enumerate(zip(la, lb, strict=True)) if x != y]
        flips = s["true_queue_first"] != s["true_queue_second"]
        swap_ok &= len(diff) == 1 and flips == (not s["same_status"])
    c["request_swap_changes_only_request_line_and_flips_truth_iff_status_differs"] = swap_ok
    eq = [m for m in order if m["same_status"]]
    per_pair = Counter(m["name_pair"] for m in eq)
    c["equal_status_8192_comparisons_512_per_pair"] = (
        len(eq) == n_cells // 4 and set(per_pair.values()) == {512} and len(per_pair) == N_PAIRS
    )
    balance = Counter((m["policy"], m["clause_order"], m["true_queue"]) for m in eq)
    c["equal_status_true_queue_balanced_in_every_policy_by_clause_cell"] = len(
        balance
    ) == 8 and set(balance.values()) == {len(eq) // 8}
    quartets = {
        (
            m["name_pair"],
            m["vector"],
            m["policy"],
            m["codebook"],
            m["clause_order"],
            m["entry_order"],
            m["wording"],
        )
        for m in order
    }
    c["quartets_8192"] = len(quartets) == n_cells // 4
    gen = [k for k in keys.values() if k["generation_subset"]]
    gen_ids = {k["id"] for k in gen}
    use = Counter(
        (k["derived"]["dx"], k["derived"]["dy"], k["factors"]["vector"], k["factors"]["name_pair"])
        for k in gen
    )
    per_vec = Counter((dx, dy, v) for dx, dy, v, _ in use)
    c["generation_subset_8192_balanced"] = (
        len(gen) == n_cells // 4
        and Counter(k["factors"]["name_pair"] for k in gen) == {j: 512 for j in range(N_PAIRS)}
        and len(per_vec) == 16
        and set(per_vec.values()) == {4}
        and all((m["first"] in gen_ids) == (m["second"] in gen_ids) for m in order + swaps)
    )
    counts = {
        "prompts": len(keys),
        "order_matches": len(order),
        "request_swaps": len(swaps),
        "equal_status_order_matches": len(eq),
        "different_status_request_swaps": sum(not s["same_status"] for s in swaps),
        "quartets": len(quartets),
        "generation_subset": len(gen),
        "generation_identical_vectors": sum(k["derived"]["identical_reports"] for k in gen),
    }
    out = {"checks": c, "passed": all(c.values()), "counts": counts}
    if lookup:
        ml = max_lookup(keys, text)
        out["max_lookup"] = ml
        c["nuisance_only_lookups_at_chance"] = ml["best_nuisance_only"]["correct"] == len(keys) // 2
        out["passed"] = all(c.values())
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m policylens.xm1_design")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("draft-selection")
    s.add_argument("--out", type=Path, required=True)
    g = sub.add_parser("generate")
    g.add_argument("--selection", type=Path, required=True)
    g.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("audit")
    a.add_argument("--run", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "draft-selection":
        if args.out.exists():
            raise DesignError(f"{args.out} exists")
        write_json(args.out, draft_selection())
        print(args.out)
    elif args.cmd == "generate":
        print(json.dumps(write_dataset(args.selection, args.out), indent=1))
    else:
        r = audit(args.run)
        print(json.dumps(r, indent=1))
        return 0 if r["passed"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
