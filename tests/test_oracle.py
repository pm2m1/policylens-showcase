"""The reference oracle against a literal truth table and an independent XOR derivation."""

from itertools import product

import pytest

from policylens.oracle import descriptors, reference_labels
from policylens.schema import Case, Labels, Presentation, SchemaError

# Written out by hand from the brief, not generated: (D, P, K) -> (queue, token).
TRUTH_TABLE = {
    (0, 0, 0): ("A", "E"),
    (0, 0, 1): ("A", "F"),
    (0, 1, 0): ("B", "F"),
    (0, 1, 1): ("B", "E"),
    (1, 0, 0): ("B", "F"),
    (1, 0, 1): ("B", "E"),
    (1, 1, 0): ("A", "E"),
    (1, 1, 1): ("A", "F"),
}
# Literal per-record disagreement table. Two NO reports agree.
DISAGREE = {("YES", "YES"): 0, ("YES", "NO"): 1, ("NO", "YES"): 1, ("NO", "NO"): 0}
REPORTS = list(DISAGREE)


def all_cases():
    for x, y, req, p, k in product(REPORTS, REPORTS, "XY", (0, 1), (0, 1)):
        yield Case(x, y, req, p, k)


def test_oracle_matches_literal_truth_table():
    cases = list(all_cases())
    assert len(cases) == 128
    for case in cases:
        d = DISAGREE[case.x_reports if case.requested == "X" else case.y_reports]
        queue, token = TRUTH_TABLE[(d, case.policy, case.codebook)]
        assert reference_labels(case) == Labels(d=d, queue=queue, token=token), case


def test_oracle_matches_xor_derivation():
    for case in all_cases():
        reports = case.x_reports if case.requested == "X" else case.y_reports
        d = int(reports[0] != reports[1])
        labels = reference_labels(case)
        assert labels.queue_bit == d ^ case.policy
        assert labels.token_bit == d ^ case.policy ^ case.codebook


@pytest.mark.parametrize(
    ("requested", "policy", "codebook", "expected"),
    [
        ("X", 0, 0, ("B", "F")),  # worked base
        ("Y", 0, 0, ("A", "E")),  # query Y instead
        ("X", 1, 0, ("A", "E")),  # policy only
        ("X", 0, 1, ("B", "E")),  # codebook only
        ("X", 1, 1, ("A", "F")),  # both
    ],
)
def test_design_worked_examples(requested, policy, codebook, expected):
    case = Case(("YES", "NO"), ("NO", "NO"), requested, policy, codebook)
    labels = reference_labels(case)
    assert (labels.queue, labels.token) == expected


def test_irrelevant_record_never_changes_labels():
    for case in all_cases():
        for other in REPORTS:
            field = "y_reports" if case.requested == "X" else "x_reports"
            changed = Case(**{**case.__dict__, field: other})
            assert reference_labels(changed) == reference_labels(case)


def test_descriptors_partition_strata():
    seen = {}
    for case in all_cases():
        desc = descriptors(case)
        assert desc["g"] == int(desc["dx"] or desc["dy"])
        assert desc["hard"] == (desc["dx"] != desc["dy"])
        seen[desc["stratum"]] = seen.get(desc["stratum"], 0) + 1
    assert seen == {"neither": 32, "irrelevant_only": 32, "relevant_only": 32, "both": 32}


@pytest.mark.parametrize(
    "fields",
    [
        {"x_reports": ("yes", "NO")},
        {"x_reports": ("YES",)},
        {"x_reports": ("YES", "NO", "NO")},
        {"x_reports": "YESNO"},
        {"y_reports": (1, 0)},
        {"requested": "Z"},
        {"requested": "x"},
        {"policy": 2},
        {"policy": True},
        {"policy": "0"},
        {"codebook": -1},
        {"codebook": 1.0},
    ],
)
def test_case_rejects_malformed_fields(fields):
    base = {
        "x_reports": ("YES", "NO"),
        "y_reports": ("NO", "NO"),
        "requested": "X",
        "policy": 0,
        "codebook": 0,
    }
    with pytest.raises(SchemaError):
        Case(**{**base, **fields})


def test_case_from_dict_rejects_missing_and_extra_keys():
    good = Case(("YES", "NO"), ("NO", "NO"), "X", 0, 0).to_dict()
    with pytest.raises(SchemaError):
        Case.from_dict({k: v for k, v in good.items() if k != "policy"})
    with pytest.raises(SchemaError):
        Case.from_dict({**good, "queue": "A"})


def test_labels_reject_inconsistent_bits():
    good = Labels(d=1, queue="B", token="F").to_dict()
    assert Labels.from_dict(good) == Labels(1, "B", "F")
    with pytest.raises(SchemaError):
        Labels.from_dict({**good, "token_bit": 0})
    with pytest.raises(SchemaError):
        Labels.from_dict({**good, "queue": "C"})


@pytest.mark.parametrize(
    "fields",
    [
        {"x_name": "alder"},
        {"x_name": "Elm"},  # reserved initial (code letter)
        {"x_name": "Two Words"},
        {"y_name": "Cedar"},  # same as x_name
        {"order": "ZX"},
        {"template": -1},
    ],
)
def test_presentation_rejects_malformed_fields(fields):
    base = {"x_name": "Cedar", "y_name": "Maple", "template": 0, "order": "XY"}
    with pytest.raises(SchemaError):
        Presentation(**{**base, **fields})
