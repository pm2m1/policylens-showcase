"""Reference oracle: the task rules written directly as lookup rules.

This module deliberately avoids the XOR formulation. The test suite checks it against a
literal truth table and against the XOR derivation (tests/test_oracle.py), never against
generated labels.
"""

from __future__ import annotations

from policylens.schema import NO, Case, Labels, check_bit, check_choice

# Policy P=0 sends disagreement to queue B and agreement to queue A; P=1 reverses the routes.
POLICY_ROUTES = {
    0: {"disagree": "B", "agree": "A"},
    1: {"disagree": "A", "agree": "B"},
}
# Codebook K=0 writes queue A as E and queue B as F; K=1 reverses the letters.
CODEBOOKS = {
    0: {"A": "E", "B": "F"},
    1: {"A": "F", "B": "E"},
}
# Strata by (requested-record disagreement D, other-record disagreement I).
STRATA = {
    (0, 0): "neither",
    (0, 1): "irrelevant_only",
    (1, 0): "relevant_only",
    (1, 1): "both",
}


def disagrees(reports: tuple[str, str]) -> int:
    """1 when a record's two reports differ. Two NO reports agree."""
    return int(reports[0] != reports[1])


def route(d: int, policy: int) -> str:
    return POLICY_ROUTES[check_bit("policy", policy)]["disagree" if check_bit("d", d) else "agree"]


def encode(queue: str, codebook: int) -> str:
    return CODEBOOKS[check_bit("codebook", codebook)][check_choice("queue", queue, ("A", "B"))]


def reference_labels(case: Case) -> Labels:
    d = disagrees(case.reports(case.requested))
    queue = route(d, case.policy)
    return Labels(d=d, queue=queue, token=encode(queue, case.codebook))


def descriptors(case: Case) -> dict:
    """Evidence descriptors used for balance checks and strata. Never shown to a model."""
    d = disagrees(case.reports(case.requested))
    i = disagrees(case.reports(case.other))
    requested = case.reports(case.requested)
    return {
        "dx": disagrees(case.x_reports),
        "dy": disagrees(case.y_reports),
        "i": i,
        "g": int(d or i),
        "hard": d != i,
        "requested_pair": "/".join(requested),
        "negative_agreement": requested == (NO, NO),
        "stratum": STRATA[(d, i)],
    }
