"""Typed, validated records for one PolicyLens view.

Three groups are kept apart on purpose:

* ``Case``: the semantic inputs (evidence, requested record, policy, codebook).
* ``Presentation``: how a case is shown (record names, wording template, display order).
* ``Labels``: designed outputs (requested-record disagreement D, queue, token).

Every constructor validates its fields and raises ``SchemaError`` on anything unexpected.
Booleans are rejected where an integer bit is required, because ``True == 1`` in Python
would otherwise let malformed JSON pass silently.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

YES, NO = "YES", "NO"
REPORT_VALUES = (YES, NO)
ROLES = ("X", "Y")
QUEUES = ("A", "B")  # bit 0, bit 1
TOKENS = ("E", "F")  # bit 0, bit 1; provisional strings pending tokenizer checks
ORDERS = ("XY", "YX")  # which internal role is displayed first
NAME_RE = re.compile(r"[A-Z][a-z]+")
# Initials of queue letters, code letters, internal roles and YES/NO are not used for names.
RESERVED_INITIALS = frozenset("ABEFNXY")


class SchemaError(ValueError):
    """A field is missing, has the wrong type, or has a value outside its domain."""


def check_bit(field: str, value: Any) -> int:
    if type(value) is not int or value not in (0, 1):
        raise SchemaError(f"{field} must be the integer 0 or 1, got {value!r}")
    return value


def check_choice(field: str, value: Any, choices: tuple[str, ...]) -> str:
    if type(value) is not str or value not in choices:
        raise SchemaError(f"{field} must be one of {choices}, got {value!r}")
    return value


def check_reports(field: str, value: Any) -> tuple[str, str]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise SchemaError(f"{field} must be a pair of reports, got {value!r}")
    for item in value:
        check_choice(field, item, REPORT_VALUES)
    return (value[0], value[1])


def check_name(field: str, value: Any) -> str:
    if type(value) is not str or not NAME_RE.fullmatch(value):
        raise SchemaError(f"{field} must be one capitalised word, got {value!r}")
    if value[0] in RESERVED_INITIALS:
        raise SchemaError(f"{field} may not start with a reserved letter, got {value!r}")
    return value


def check_keys(field: str, data: Any, expected: set[str]) -> dict:
    if not isinstance(data, dict):
        raise SchemaError(f"{field} must be an object, got {type(data).__name__}")
    missing, extra = expected - data.keys(), data.keys() - expected
    if missing or extra:
        raise SchemaError(f"{field} has missing {sorted(missing)} / unexpected {sorted(extra)}")
    return data


@dataclass(frozen=True)
class Case:
    """Semantic inputs of one view. Roles X and Y are internal and never shown."""

    x_reports: tuple[str, str]
    y_reports: tuple[str, str]
    requested: str
    policy: int
    codebook: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "x_reports", check_reports("x_reports", self.x_reports))
        object.__setattr__(self, "y_reports", check_reports("y_reports", self.y_reports))
        check_choice("requested", self.requested, ROLES)
        check_bit("policy", self.policy)
        check_bit("codebook", self.codebook)

    def reports(self, role: str) -> tuple[str, str]:
        check_choice("role", role, ROLES)
        return self.x_reports if role == "X" else self.y_reports

    @property
    def other(self) -> str:
        return "Y" if self.requested == "X" else "X"

    def to_dict(self) -> dict:
        return {
            "x_reports": list(self.x_reports),
            "y_reports": list(self.y_reports),
            "requested": self.requested,
            "policy": self.policy,
            "codebook": self.codebook,
        }

    @classmethod
    def from_dict(cls, data: Any) -> Case:
        check_keys("case", data, {"x_reports", "y_reports", "requested", "policy", "codebook"})
        return cls(**data)


@dataclass(frozen=True)
class Presentation:
    """Surface form of a view: names, wording template and display order."""

    x_name: str
    y_name: str
    template: int
    order: str

    def __post_init__(self) -> None:
        check_name("x_name", self.x_name)
        check_name("y_name", self.y_name)
        if self.x_name == self.y_name:
            raise SchemaError(f"record names must differ, got {self.x_name!r} twice")
        if type(self.template) is not int or self.template < 0:
            raise SchemaError(f"template must be a non-negative integer, got {self.template!r}")
        check_choice("order", self.order, ORDERS)

    def name(self, role: str) -> str:
        check_choice("role", role, ROLES)
        return self.x_name if role == "X" else self.y_name

    @property
    def displayed_roles(self) -> tuple[str, str]:
        return ("X", "Y") if self.order == "XY" else ("Y", "X")

    def to_dict(self) -> dict:
        return {
            "x_name": self.x_name,
            "y_name": self.y_name,
            "template": self.template,
            "order": self.order,
        }

    @classmethod
    def from_dict(cls, data: Any) -> Presentation:
        check_keys("presentation", data, {"x_name", "y_name", "template", "order"})
        return cls(**data)


@dataclass(frozen=True)
class Labels:
    """Designed outputs. Bits use A/E = 0 and B/F = 1."""

    d: int
    queue: str
    token: str

    def __post_init__(self) -> None:
        check_bit("d", self.d)
        check_choice("queue", self.queue, QUEUES)
        check_choice("token", self.token, TOKENS)

    @property
    def queue_bit(self) -> int:
        return QUEUES.index(self.queue)

    @property
    def token_bit(self) -> int:
        return TOKENS.index(self.token)

    def to_dict(self) -> dict:
        return {
            "d": self.d,
            "queue": self.queue,
            "queue_bit": self.queue_bit,
            "token": self.token,
            "token_bit": self.token_bit,
        }

    @classmethod
    def from_dict(cls, data: Any) -> Labels:
        check_keys("labels", data, {"d", "queue", "queue_bit", "token", "token_bit"})
        labels = cls(d=data["d"], queue=data["queue"], token=data["token"])
        if check_bit("queue_bit", data["queue_bit"]) != labels.queue_bit:
            raise SchemaError(f"queue_bit {data['queue_bit']} contradicts queue {labels.queue}")
        if check_bit("token_bit", data["token_bit"]) != labels.token_bit:
            raise SchemaError(f"token_bit {data['token_bit']} contradicts token {labels.token}")
        return labels
