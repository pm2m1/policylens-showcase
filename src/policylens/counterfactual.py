"""Counterfactual pairs with prespecified targets for future interventions.

A pair is (recipient, donor). The donor is the recipient with named edits applied. For each
pair we precompute the token a patched recipient would emit under idealised single-variable
hypotheses about what the patched site carries from the donor (everything else is read from
the recipient). R is the record the RECIPIENT requests.

  none         nothing task-relevant: the recipient's own token
  evidence     the whole evidence (all four reports)
  first_only   only R's first report      second_only   only R's second report
  request      which record is requested  d             the donor's own requested disagreement
  policy       routing policy             codebook      queue-to-letter codebook
  queue        the donor's queue          token         the donor's output letter

These targets are fixed before any model is run. An intervention and its control must be
scored against the SAME target for a given pair. The hypotheses are idealisations: a real
site can carry mixtures, and a full residual patch moves many features at once.
"""

from __future__ import annotations

from dataclasses import replace

from policylens.oracle import encode, reference_labels, route
from policylens.schema import NO, YES, Case

# Primary pair types: donors stay inside the recipient's 32-view block.
PAIR_EDITS = {
    "relevant_flip": ("second_req",),
    "irrelevant_flip": ("second_other",),
    "request_swap": ("requested",),
    "policy_flip": ("policy",),
    "codebook_flip": ("codebook",),
    "relevant_and_policy_flip": ("second_req", "policy"),  # D flips, queue and token fixed
    "policy_and_codebook_flip": ("policy", "codebook"),  # D fixed, queue flips, token fixed
    "relevant_and_codebook_flip": ("second_req", "codebook"),  # D and queue flip, token fixed
}
HYPOTHESES = (
    "none",
    "evidence",
    "first_only",
    "second_only",
    "request",
    "d",
    "policy",
    "codebook",
    "queue",
    "token",
)


def _flip(report: str) -> str:
    return NO if report == YES else YES


def _edit_reports(case: Case, role: str, index: int) -> Case:
    field = "x_reports" if role == "X" else "y_reports"
    reports = list(case.reports(role))
    reports[index] = _flip(reports[index])
    return replace(case, **{field: tuple(reports)})


def apply_edits(case: Case, edits: tuple[str, ...]) -> Case:
    """Apply edits in order. Report edits name the record relative to the ORIGINAL request."""
    requested, other = case.requested, case.other
    for edit in edits:
        if edit in ("first_req", "second_req", "first_other", "second_other"):
            role = requested if edit.endswith("_req") else other
            case = _edit_reports(case, role, 0 if edit.startswith("first") else 1)
        elif edit == "requested":
            case = replace(case, requested=case.other)
        elif edit in ("policy", "codebook"):
            case = replace(case, **{edit: 1 - getattr(case, edit)})
        else:
            raise ValueError(f"unknown edit {edit!r}")
    return case


def apply_edit(case: Case, pair_type: str) -> Case:
    return apply_edits(case, PAIR_EDITS[pair_type])


def hypothesis_targets(recipient: Case, donor: Case) -> dict[str, str]:
    rec, don = reference_labels(recipient), reference_labels(donor)
    role = recipient.requested
    rec_r, don_r = recipient.reports(role), donor.reports(role)
    field = "x_reports" if role == "X" else "y_reports"
    swap = {
        "evidence": replace(recipient, x_reports=donor.x_reports, y_reports=donor.y_reports),
        "first_only": replace(recipient, **{field: (don_r[0], rec_r[1])}),
        "second_only": replace(recipient, **{field: (rec_r[0], don_r[1])}),
        "request": replace(recipient, requested=donor.requested),
        "policy": replace(recipient, policy=donor.policy),
        "codebook": replace(recipient, codebook=donor.codebook),
    }
    targets = {"none": rec.token, "token": don.token}
    targets |= {name: reference_labels(case).token for name, case in swap.items()}
    targets["d"] = encode(route(don.d, recipient.policy), recipient.codebook)
    targets["queue"] = encode(don.queue, recipient.codebook)
    return {name: targets[name] for name in HYPOTHESES}


def signature(block: int, case: Case) -> tuple:
    return (block, case.x_reports, case.y_reports, case.requested, case.policy, case.codebook)


def pair_row(
    recipient: str, donor: str, pair_type: str, rec: Case, don: Case, version: str
) -> dict:
    return {
        "design_version": version,
        "recipient": recipient,
        "donor": donor,
        "pair_type": pair_type,
        "targets": hypothesis_targets(rec, don),
    }


def build_pairs(keys: list[dict], version: str) -> list[dict]:
    """One pair per (recipient view, primary pair type). Raises if a donor view is missing."""
    index = {signature(k["block"], Case.from_dict(k["case"])): k["id"] for k in keys}
    pairs = []
    for key in keys:
        recipient = Case.from_dict(key["case"])
        for pair_type in PAIR_EDITS:
            donor = apply_edit(recipient, pair_type)
            donor_id = index[signature(key["block"], donor)]
            pairs.append(pair_row(key["id"], donor_id, pair_type, recipient, donor, version))
    return sorted(pairs, key=lambda p: (p["recipient"], p["pair_type"]))


def predicts_change(pair: dict) -> dict[str, bool]:
    """Which hypotheses predict that the patched output differs from the recipient's."""
    return {h: pair["targets"][h] != pair["targets"]["none"] for h in pair["targets"]}
