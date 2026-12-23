"""Rendering is reversible, unambiguous, label-free, and invariant to names and order."""

from itertools import product

import pytest
from helpers import load

from policylens.oracle import reference_labels
from policylens.render import (
    TEMPLATES,
    ParseError,
    display_of,
    leakage_problems,
    parse,
    render,
)
from policylens.schema import Case, Presentation

REPORTS = [("YES", "YES"), ("YES", "NO"), ("NO", "YES"), ("NO", "NO")]


def every_case():
    for x, y, req, p, k in product(REPORTS, REPORTS, "XY", (0, 1), (0, 1)):
        yield Case(x, y, req, p, k)


@pytest.mark.parametrize("template", range(len(TEMPLATES)))
@pytest.mark.parametrize("order", ["XY", "YX"])
def test_round_trip_every_case(template, order):
    pres = Presentation("Cedar", "Maple", template, order)
    for case in every_case():
        prompt = render(case, pres)
        display = parse(prompt)
        assert display == display_of(case, pres)
        assert display.to_case("Cedar") == case
        assert leakage_problems(prompt) == []


def test_names_and_display_order_preserve_labels():
    for case in every_case():
        expected = reference_labels(case)
        for template, order, (xn, yn) in product(
            range(len(TEMPLATES)), ("XY", "YX"), [("Cedar", "Maple"), ("Zinnia", "Oak")]
        ):
            display = parse(render(case, Presentation(xn, yn, template, order)))
            # Roles are assigned from the prompt alone (first displayed = X); labels must agree.
            first = display.records[0][0]
            assert reference_labels(display.to_case(first)) == expected


def test_generated_prompts_round_trip(pilot_dir):
    keys = {k["id"]: k for k in load(pilot_dir, "keys.jsonl")}
    for row in load(pilot_dir, "prompts.jsonl"):
        key = keys[row["id"]]
        case, pres = Case.from_dict(key["case"]), Presentation.from_dict(key["presentation"])
        assert parse(row["prompt"]) == display_of(case, pres)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p + " F",
        lambda p: p.replace("YES", "MAYBE", 1),
        lambda p: p.replace("queue A", "queue C", 1),
        lambda p: "Extra line\n" + p,
        lambda p: p.replace("\n", "\n\n", 1),
    ],
)
def test_parse_rejects_altered_prompts(mutate):
    prompt = render(
        Case(("YES", "NO"), ("NO", "NO"), "X", 0, 0), Presentation("Cedar", "Maple", 0, "XY")
    )
    with pytest.raises(ParseError):
        parse(mutate(prompt))


def test_parse_rejects_inconsistent_mappings():
    prompt = render(
        Case(("YES", "NO"), ("NO", "NO"), "X", 0, 0), Presentation("Cedar", "Maple", 0, "XY")
    )
    with pytest.raises(ParseError):  # both policy routes point to the same queue
        parse(prompt.replace("use queue A", "use queue B"))
    with pytest.raises(ParseError):  # requested record not displayed
        parse(prompt.replace("Requested record: Cedar", "Requested record: Olive"))


@pytest.mark.parametrize(
    "inject",
    [
        lambda p: p.replace("Answer:", "pl-0123456789ab\nAnswer:"),  # view id
        lambda p: p.replace("Answer:", "pl2a-0123456789ab\nAnswer:"),  # versioned aux id
        lambda p: p + " F",  # answer appended
        lambda p: p.replace("Requested record:", "Requested record (X):"),  # internal role
        lambda p: p.replace("Synthetic", "Expected label B. Synthetic"),  # evaluator remark
        lambda p: p.replace("Synthetic", "Hard case. Synthetic"),  # metadata
        lambda p: p.replace("Synthetic", '{"d": 1} Synthetic'),  # serialized fields
        lambda p: p.replace("Synthetic", "Synthétique"),  # non-ASCII
    ],
)
def test_leakage_detector_catches_injections(inject):
    prompt = render(
        Case(("YES", "NO"), ("NO", "NO"), "X", 0, 0), Presentation("Cedar", "Maple", 0, "XY")
    )
    assert leakage_problems(prompt) == []
    assert leakage_problems(inject(prompt)) != []
