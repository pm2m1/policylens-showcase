"""Render views as natural-language prompts, and parse prompts back for audit.

Layout is fixed across templates: evidence first, then the request, policy, codebook,
instruction and a fixed answer prefix. The request comes after the evidence on purpose:
the model has to hold both records before it learns which one is relevant.

Templates vary wording, and the order in which the policy and codebook clauses state their
two mappings. Both mappings are always shown. Prompts contain no labels, IDs or metadata.
Parsing builds each template's regex from the same format strings used for rendering, and
requires exactly one template to match, so every prompt can be decoded unambiguously.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass

from policylens.oracle import CODEBOOKS, POLICY_ROUTES
from policylens.schema import Case, Presentation, SchemaError

ANSWER_PREFIX = "Answer:"

TEMPLATES: tuple[dict[str, str | None], ...] = (
    {
        "intro": "Synthetic routing exercise. Each record below has two trusted reports, "
        "and each report is YES or NO.",
        "header": None,
        "record": "Record {name}: first report {r1}, second report {r2}.",
        "request": "Requested record: {name}.",
        "policy": "Routing rule: if the requested record's two reports disagree, use queue "
        "{q_dis}; if they agree, use queue {q_agr}.",
        "codebook": "Output code: queue A is written {code_a} and queue B is written {code_b}.",
        "instruction": "Reply with the output code for the requested record's queue.",
    },
    {
        "intro": "This is a synthetic queue-assignment task. It does not approve or deny anything.",
        "header": "Reports (each trusted, each YES or NO):",
        "record": "- {name}: report one = {r1}; report two = {r2}",
        "request": "The record in question is {name}.",
        "policy": "Policy: when the two reports for the record in question agree, assign "
        "queue {q_agr}; when they disagree, assign queue {q_dis}.",
        "codebook": "Codebook: write {code_b} for queue B and {code_a} for queue A.",
        "instruction": "Give only the code.",
    },
    {
        "intro": "Below are two records from a synthetic sorting exercise. Every report is "
        "trusted and reads YES or NO.",
        "header": None,
        "record": "{name} has two reports: {r1} then {r2}.",
        "request": "Record to route: {name}.",
        "policy": "Rule: if the two reports of the record to route agree, it goes to queue "
        "{q_agr}; if they disagree, it goes to queue {q_dis}.",
        "codebook": "Codes: queue A -> {code_a}, queue B -> {code_b}.",
        "instruction": "Write the code of the queue for the record to route.",
    },
    {
        "intro": "Synthetic sorting drill with two records. Reports are trusted and are "
        "either YES or NO.",
        "header": "Evidence",
        "record": "{name}: report 1 is {r1}, report 2 is {r2}.",
        "request": "Selected record: {name}.",
        "policy": "Queue rule: disagreement between the selected record's reports means "
        "queue {q_dis}; agreement means queue {q_agr}.",
        "codebook": "Letter key: for queue B write {code_b}; for queue A write {code_a}.",
        "instruction": "Respond with the letter for the selected record's queue.",
    },
)

_FIELD_PATTERNS = {
    "name": r"[A-Z][a-z]+",
    "r1": "YES|NO",
    "r2": "YES|NO",
    "q_dis": "[AB]",
    "q_agr": "[AB]",
    "code_a": "[EF]",
    "code_b": "[EF]",
}
_GROUP_PREFIX = {"record_1": "first_", "record_2": "second_", "request": "req_"}


class ParseError(ValueError):
    """A prompt does not match exactly one template, or its fields are inconsistent."""


def template(template_id: int) -> dict[str, str | None]:
    if type(template_id) is not int or not 0 <= template_id < len(TEMPLATES):
        raise SchemaError(f"unknown template {template_id!r}")
    return TEMPLATES[template_id]


def line_roles(template_id: int) -> list[str]:
    """Role of each prompt line, in order."""
    header = ["header"] if template(template_id)["header"] is not None else []
    return [
        "intro",
        *header,
        "record_1",
        "record_2",
        "request",
        "policy",
        "codebook",
        "instruction",
        "prefix",
    ]


@dataclass(frozen=True)
class Display:
    """Everything a prompt shows, in display order. Internal roles X/Y are not visible."""

    template: int
    records: tuple[tuple[str, str, str], tuple[str, str, str]]  # (name, report1, report2)
    requested_name: str
    policy: int
    codebook: int

    def _record(self, requested: bool) -> tuple[str, str]:
        for name, r1, r2 in self.records:
            if (name == self.requested_name) == requested:
                return (r1, r2)
        raise ParseError(f"requested record {self.requested_name!r} is not displayed")

    @property
    def requested_reports(self) -> tuple[str, str]:
        return self._record(requested=True)

    @property
    def other_reports(self) -> tuple[str, str]:
        return self._record(requested=False)

    def to_case(self, x_name: str) -> Case:
        """Rebuild the semantic case, using the key's X name to assign internal roles."""
        by_name = {name: (r1, r2) for name, r1, r2 in self.records}
        if x_name not in by_name:
            raise ParseError(f"record {x_name!r} is not displayed")
        (y_name,) = set(by_name) - {x_name}
        return Case(
            x_reports=by_name[x_name],
            y_reports=by_name[y_name],
            requested="X" if self.requested_name == x_name else "Y",
            policy=self.policy,
            codebook=self.codebook,
        )


def display_of(case: Case, pres: Presentation) -> Display:
    records = tuple((pres.name(role), *case.reports(role)) for role in pres.displayed_roles)
    return Display(
        template=pres.template,
        records=records,
        requested_name=pres.name(case.requested),
        policy=case.policy,
        codebook=case.codebook,
    )


def render(case: Case, pres: Presentation) -> str:
    t = template(pres.template)
    first, second = (
        t["record"].format(name=pres.name(role), r1=case.reports(role)[0], r2=case.reports(role)[1])
        for role in pres.displayed_roles
    )
    routes, codes = POLICY_ROUTES[case.policy], CODEBOOKS[case.codebook]
    lines = {
        "intro": t["intro"],
        "header": t["header"],
        "record_1": first,
        "record_2": second,
        "request": t["request"].format(name=pres.name(case.requested)),
        "policy": t["policy"].format(q_dis=routes["disagree"], q_agr=routes["agree"]),
        "codebook": t["codebook"].format(code_a=codes["A"], code_b=codes["B"]),
        "instruction": t["instruction"],
        "prefix": ANSWER_PREFIX,
    }
    return "\n".join(lines[role] for role in line_roles(pres.template))


def _line_regex(fmt: str, prefix: str) -> str:
    parts = []
    for literal, field, _, _ in string.Formatter().parse(fmt):
        parts.append(re.escape(literal))
        if field is not None:
            parts.append(f"(?P<{prefix}{field}>{_FIELD_PATTERNS[field]})")
    return "".join(parts)


def _prompt_regex(template_id: int) -> re.Pattern[str]:
    t = template(template_id)
    pieces = []
    for role in line_roles(template_id):
        fmt = (
            ANSWER_PREFIX
            if role == "prefix"
            else t["record" if role.startswith("record") else role]
        )
        pieces.append(_line_regex(fmt, _GROUP_PREFIX.get(role, "")))
    return re.compile("\n".join(pieces))


_PROMPT_REGEXES = tuple(_prompt_regex(i) for i in range(len(TEMPLATES)))


def _invert(table: dict[int, dict[str, str]], wanted: dict[str, str], what: str) -> int:
    matches = [key for key, mapping in table.items() if mapping == wanted]
    if len(matches) != 1:
        raise ParseError(f"{what} mapping {wanted} is not a valid {what}")
    return matches[0]


def parse(prompt: str) -> Display:
    matches = [(i, m) for i, rx in enumerate(_PROMPT_REGEXES) if (m := rx.fullmatch(prompt))]
    if len(matches) != 1:
        raise ParseError(f"prompt matches {len(matches)} templates; expected exactly 1")
    template_id, m = matches[0]
    records = (
        (m["first_name"], m["first_r1"], m["first_r2"]),
        (m["second_name"], m["second_r1"], m["second_r2"]),
    )
    if records[0][0] == records[1][0]:
        raise ParseError("both records have the same name")
    if m["req_name"] not in (records[0][0], records[1][0]):
        raise ParseError(f"requested record {m['req_name']!r} is not displayed")
    policy = _invert(POLICY_ROUTES, {"disagree": m["q_dis"], "agree": m["q_agr"]}, "policy")
    codebook = _invert(CODEBOOKS, {"A": m["code_a"], "B": m["code_b"]}, "codebook")
    return Display(template_id, records, m["req_name"], policy, codebook)


FIELDS = (
    "first_name", "first_r1", "first_r2",
    "second_name", "second_r1", "second_r2",
    "req_name", "q_dis", "q_agr", "code_a", "code_b",
)  # fmt: skip


def field_spans(prompt: str) -> dict[str, tuple[int, int]]:
    """Character span of every variable field in a prompt, from the matching template."""
    matches = [m for rx in _PROMPT_REGEXES if (m := rx.fullmatch(prompt))]
    if len(matches) != 1:
        raise ParseError(f"prompt matches {len(matches)} templates; expected exactly 1")
    return {field: matches[0].span(field) for field in FIELDS}


# Strings that must never reach a model: IDs, field names, evaluator vocabulary, role letters.
_LEAK_PATTERNS = (
    re.compile(r"pl[0-9a-z]*-[0-9a-f]{12}"),  # IDs of any design version
    re.compile(r"[{}\[\]_]"),
    re.compile(r"\b[XY]\b"),
    re.compile(
        r"(?i)\b(?:labels?|expected|correct|oracle|stratum|hard|irrelevant|relevant|view|"
        r"block|split|dev|confirm|token|bit|hint|answer\s+key|metadata|answer\s+is)\b"
    ),
)


def leakage_problems(prompt: str) -> list[str]:
    """Return reasons a prompt may leak labels or metadata (empty list when clean)."""
    problems = [
        f"matches forbidden pattern {rx.pattern!r}" for rx in _LEAK_PATTERNS if rx.search(prompt)
    ]
    if not prompt.isascii():
        problems.append("contains non-ASCII characters")
    if not prompt.endswith("\n" + ANSWER_PREFIX) or prompt.count(ANSWER_PREFIX) != 1:
        problems.append("does not end with exactly one fixed answer prefix")
    # Each code letter appears once (in the codebook), each queue letter twice (policy+codebook).
    for letter, expected in (("E", 1), ("F", 1), ("A", 2), ("B", 2)):
        count = len(re.findall(rf"\b{letter}\b", prompt))
        if count != expected:
            problems.append(f"standalone {letter!r} appears {count} times, expected {expected}")
    return problems
