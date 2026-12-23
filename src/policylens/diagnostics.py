"""Separate donor-diagnostic suite (not extra independent observations).

At v1 every primary donor kept both records' first reports, so transferring only the
recipient-selected record's second report predicted the same token as transferring the
whole evidence on all 4,096 pairs. This suite adds donors that edit the recipient-selected
record's FIRST report, its second report, or both, plus request swaps on recipients where
D != I. Names, template, display order, request (unless swapped), policy, codebook and the
other record's reports are preserved. Donors whose first report changes fall outside the
32-view block and are rendered as auxiliary views with the recipient's own presentation;
no other block is substituted.

Edits and what they do to the recipient-selected record R:
  diag_flip_first              R's first report flips      D flips
  diag_flip_second             R's second report flips     D flips   (same as relevant_flip)
  diag_flip_both               both flip (polarity)        D preserved
  diag_request_swap            other record requested      evidence unchanged; D becomes I
  diag_request_swap_flip_both  both of R flip, then swap   D becomes I; R's polarity reversed
The two request-swap types are generated only for recipients with D != I.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from itertools import product

from policylens.counterfactual import apply_edits, pair_row, signature
from policylens.render import render
from policylens.schema import Case, Presentation

DIAG_EDITS = {
    "diag_flip_first": ("first_req",),
    "diag_flip_second": ("second_req",),
    "diag_flip_both": ("first_req", "second_req"),
    "diag_request_swap": ("requested",),
    "diag_request_swap_flip_both": ("first_req", "second_req", "requested"),
}
HARD_ONLY = frozenset({"diag_request_swap", "diag_request_swap_flip_both"})
AUX_PREFIX = "pl2a-"
DIAG_HYPOTHESES = ("none", "evidence", "first_only", "second_only", "request", "d")


def displayed_first_reports(key: dict) -> tuple[str, str]:
    case, pres = Case.from_dict(key["case"]), Presentation.from_dict(key["presentation"])
    return tuple(case.reports(role)[0] for role in pres.displayed_roles)


def diagnostic_blocks(keys: list[dict]) -> tuple[int, ...]:
    """One block per template, all four displayed first-report patterns different, display
    orders split 2/2. The lexicographically first such choice, so it is deterministic."""
    info = {}
    for key in keys:
        pres = key["presentation"]
        info[key["block"]] = (pres["template"], pres["order"], displayed_first_reports(key))
    by_template = {t: sorted(b for b, (bt, _, _) in info.items() if bt == t) for t in range(4)}
    candidates = []
    for choice in product(*(by_template[t] for t in range(4))):
        patterns = {info[b][2] for b in choice}
        orders = [info[b][1] for b in choice]
        if len(patterns) == 4 and orders.count("XY") == 2:
            candidates.append(tuple(sorted(choice)))
    if not candidates:
        raise RuntimeError("no balanced choice of diagnostic blocks exists")
    return min(candidates)


def aux_id(seed: int, version: str, block: int, case: Case) -> str:
    text = (
        f"policylens/{version}/seed={seed}/diagnostic/block={block}/case={signature(block, case)}"
    )
    return AUX_PREFIX + hashlib.sha256(text.encode()).hexdigest()[:12]


def build_diagnostics(
    keys: list[dict],
    seed: int,
    version: str,
    make_key: Callable[[str, int, Case, Presentation, str], dict],
) -> tuple[list[dict], list[str], list[dict]]:
    """Return (auxiliary key rows, their prompts, diagnostic pairs)."""
    primary = {signature(k["block"], Case.from_dict(k["case"])): k["id"] for k in keys}
    chosen = set(diagnostic_blocks(keys))
    aux: dict[str, tuple[dict, str]] = {}
    pairs = []
    for key in sorted(keys, key=lambda k: k["id"]):
        if key["block"] not in chosen:
            continue
        recipient = Case.from_dict(key["case"])
        pres = Presentation.from_dict(key["presentation"])
        for pair_type, edits in DIAG_EDITS.items():
            if pair_type in HARD_ONLY and not key["descriptors"]["hard"]:
                continue
            donor = apply_edits(recipient, edits)
            donor_id = primary.get(signature(key["block"], donor))
            if donor_id is None:
                donor_id = aux_id(seed, version, key["block"], donor)
                if donor_id not in aux:
                    prompt = render(donor, pres)
                    aux[donor_id] = (make_key(donor_id, key["block"], donor, pres, prompt), prompt)
            pairs.append(pair_row(key["id"], donor_id, pair_type, recipient, donor, version))
    ordered = sorted(aux.values(), key=lambda kp: kp[0]["id"])
    pairs.sort(key=lambda p: (p["recipient"], p["pair_type"]))
    return [k for k, _ in ordered], [p for _, p in ordered], pairs
