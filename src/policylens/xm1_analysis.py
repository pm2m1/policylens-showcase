"""xm1 analysis: Study A (pos1 estimand, frozen helpers) and Study B (clause-order design).

Input is one outcome per prompt for ONE configuration and ONE outcome type: a letter
("E"/"F") or None (invalid). Outcomes of different types or configurations are never pooled
here. Invalid outcomes stay in every denominator and count as "not that queue".

Study B primary (draft, brief section 5): over the 8,192 equal-status fixed-request order
comparisons, d = 1[queue = L | requested first] - 1[queue = L | requested second], where L is
the queue named in the first-listed policy clause; estimate = 100 * mean(d), reported with
the 16 name-pair effects. Exact identity (checked on every call):

    sum(d) = sum(dg | agreement clause first) + sum(dv - dg | agreement clause second)

with g = 1[queue = agreement queue] and v = 1[valid]. The primary estimate therefore
mixes the clause-position contrast with any order-driven change in validity; both terms are
reported. Standard library only.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product

from policylens import position_analysis as pa
from policylens import xm1_design as xd
from policylens.oracle import CODEBOOKS

STATES = ("A", "B", "invalid")


class AnalysisError(ValueError):
    pass


def decode(letter: str | None, codebook: int) -> str:
    if letter is None:
        return "invalid"
    if letter not in xd.LETTERS:
        raise AnalysisError(f"not a letter: {letter!r}")
    return next(q for q, c in xd.CODE[codebook].items() if c == letter)


def bind(data: dict, letters: dict[str, str | None]) -> dict[str, str]:
    if set(letters) != set(data["keys"]):
        raise AnalysisError("outcomes do not cover exactly the dataset inputs")
    return {i: decode(letters[i], data["keys"][i]["factors"]["codebook"]) for i in letters}


def _other(q: str) -> str:
    return "B" if q == "A" else "A"


def _pp(num: int, n: int) -> float | None:
    return round(100 * num / n, 4) if n else None


def sign_flip(numerators: list[int]) -> dict:
    """Exact enumeration of all 2^n sign masks (|sum| >= observed counts as extreme).
    A descriptive sensitivity calculation: the curated pairs are not a random sample."""
    observed = abs(sum(numerators))
    count = 0
    for mask in range(2 ** len(numerators)):
        s = sum(-x if (mask >> i) & 1 else x for i, x in enumerate(numerators))
        count += abs(s) >= observed
    return {"count": count, "masks": 2 ** len(numerators), "p": f"{count}/{2 ** len(numerators)}"}


def contrast(rows: list[dict], q: dict, target) -> dict:
    """Requested-first minus requested-second rate of `target(row, queue)`, pair-weighted
    over the name pairs present (all pairs are equally sized in a balanced subset)."""
    by_pair: dict[int, list[int]] = defaultdict(list)
    for m in rows:
        by_pair[m["name_pair"]].append(
            int(target(m, q[m["first"]])) - int(target(m, q[m["second"]]))
        )
    pairs = {
        str(j): {"n": len(v), "numerator": sum(v), "effect_pp": _pp(sum(v), len(v))}
        for j, v in sorted(by_pair.items())
    }
    n = sum(len(v) for v in by_pair.values())
    num = sum(sum(v) for v in by_pair.values())
    sizes = {len(v) for v in by_pair.values()}
    est = (
        sum(Fraction(p["numerator"], p["n"]) for p in pairs.values()) / len(pairs)
        if pairs
        else None
    )
    return {
        "comparisons": n,
        "numerator": num,
        "unweighted_pp": _pp(num, n),
        "pair_weighted_pp": round(float(100 * est), 4) if est is not None else None,
        "balanced_pairs": len(sizes) <= 1,
        "pairs": pairs,
    }


def transitions(rows: list[dict], q: dict, relative_to_L: bool = False) -> dict:
    t = Counter()
    for m in rows:
        a, b = q[m["first"]], q[m["second"]]
        if relative_to_L:
            L = m["first_clause_queue"]
            a, b = (
                "L" if a == L else "invalid" if a == "invalid" else "other",
                "L" if b == L else "invalid" if b == "invalid" else "other",
            )
        t[(a, b)] += 1
    states = ("L", "other", "invalid") if relative_to_L else STATES
    return {f"{a}->{b}": t[(a, b)] for a, b in product(states, states)}


def accuracy(rows: list[dict], q: dict) -> dict:
    first = sum(q[m["first"]] == m["true_queue"] for m in rows)
    second = sum(q[m["second"]] == m["true_queue"] for m in rows)
    both = sum(q[m["first"]] == m["true_queue"] == q[m["second"]] for m in rows)
    n = len(rows)
    return {
        "n": n,
        "requested_first_correct": first,
        "requested_second_correct": second,
        "both_correct": both,
        "change_pp": _pp(first - second, n),
    }


def _is_L(m, queue):
    return queue == m["first_clause_queue"]


def _agree_q(m):
    L = m["first_clause_queue"]
    return L if m["first_clause_kind"] == "agree" else _other(L)


def _is_agree(m, queue):
    return queue == _agree_q(m)


def _valid(m, queue):
    return queue != "invalid"


def _is_B(m, queue):
    return queue == "B"


def primary(rows: list[dict], q: dict) -> dict:
    p = contrast(rows, q, _is_L)
    nums = [p["pairs"][j]["numerator"] for j in sorted(p["pairs"], key=int)]
    effects = {j: Fraction(v["numerator"], v["n"]) for j, v in p["pairs"].items()}
    loo = (
        {
            j: round(
                float(100 * sum(e for k, e in effects.items() if k != j) / (len(effects) - 1)), 4
            )
            for j in sorted(effects, key=int)
        }
        if len(effects) > 1
        else {}
    )
    af = [m for m in rows if m["first_clause_kind"] == "agree"]
    as_ = [m for m in rows if m["first_clause_kind"] == "disagree"]
    g_af = contrast(af, q, _is_agree)
    g_as = contrast(as_, q, _is_agree)
    v_as = contrast(as_, q, _valid)
    identity = g_af["numerator"] + v_as["numerator"] - g_as["numerator"]
    if identity != p["numerator"]:
        raise AnalysisError("primary numerator does not equal its clause-order decomposition")
    return {
        **p,
        "estimate_pp": p["pair_weighted_pp"],
        "transitions_L_relative": transitions(rows, q, relative_to_L=True),
        "transitions_queue": transitions(rows, q),
        "accuracy": accuracy(rows, q),
        "leave_one_pair_out_pp": loo,
        "sign_flip_sensitivity": {**sign_flip(nums), "numerators": nums},
        "decomposition": {
            "agreement_branch_contrast_agreement_first": g_af,
            "agreement_branch_contrast_agreement_second": g_as,
            "difference_first_minus_second_pp": _pp(
                g_af["numerator"] * len(as_) - g_as["numerator"] * len(af), len(af) * len(as_)
            )
            if af and as_
            else None,
            "validity_change_agreement_second": v_as,
            "identity": "sum(d) = sum(dg|agree first) + sum(dv|agree second)"
            " - sum(dg|agree second)",
            "identity_holds": True,
        },
    }


def _subset(rows, **conds):
    return [m for m in rows if all(m[k] == v for k, v in conds.items())]


def stratified(rows: list[dict], q: dict) -> dict:
    """Primary contrast by every factor that could carry an alternative explanation."""
    out = {}
    for field in (
        "entry_order",
        "policy",
        "codebook",
        "wording",
        "true_queue",
        "identical_reports",
        "first_clause_kind",
    ):
        for level in sorted({m[field] for m in rows}, key=str):
            out[f"{field}={level}"] = contrast(_subset(rows, **{field: level}), q, _is_L)
    for name, fn in (
        ("L_is_first_codebook_entry", lambda m: m["first_entry_queue"] == m["first_clause_queue"]),
        ("L_queue", lambda m: m["first_clause_queue"]),
        ("L_code", lambda m: xd.CODE[m["codebook"]][m["first_clause_queue"]]),
    ):
        for level in sorted({fn(m) for m in rows}, key=str):
            out[f"{name}={level}"] = contrast([m for m in rows if fn(m) == level], q, _is_L)
    return out


def letter_E_contrast(rows: list[dict], q: dict) -> dict:
    """Requested-first minus requested-second rate of answering the letter E."""
    return contrast(
        rows, q, lambda m, queue: queue != "invalid" and xd.CODE[m["codebook"]][queue] == "E"
    )


def queue_B_contrast(rows: list[dict], q: dict) -> dict:
    """The pos1 estimand applied to Study B cells (requested-first minus second, queue B)."""
    out = {"all": contrast(rows, q, _is_B)}
    for pol, kind in product((0, 1), ("agree", "disagree")):
        out[f"P{pol}_{kind}_first"] = contrast(
            _subset(rows, policy=pol, first_clause_kind=kind), q, _is_B
        )
    return out


def request_swaps(rows: list[dict], q: dict) -> dict:
    out = {}
    for label, sub in (
        ("all", rows),
        ("truth_A_to_B", [s for s in rows if s["true_queue_first"] == "A"]),
        ("truth_B_to_A", [s for s in rows if s["true_queue_first"] == "B"]),
    ):
        n = len(sub)
        first = sum(q[s["first"]] == s["true_queue_first"] for s in sub)
        second = sum(q[s["second"]] == s["true_queue_second"] for s in sub)
        both = sum(
            q[s["first"]] == s["true_queue_first"] and q[s["second"]] == s["true_queue_second"]
            for s in sub
        )
        changed = sum(q[s["first"]] != q[s["second"]] for s in sub)
        out[label] = {
            "n": n,
            "first_correct": first,
            "second_correct": second,
            "both_correct": both,
            "both_correct_pp": _pp(both, n),
            "answer_changed": changed,
        }
    return out


def quartets(keys: dict, q: dict, same_status: bool) -> dict:
    groups = defaultdict(list)
    for i, k in keys.items():
        if k["derived"]["same_status"] != same_status:
            continue
        f = k["factors"]
        groups[tuple(f[g] for g in xd.FACTORS if g not in ("requested", "order"))].append(i)
    if any(len(v) != 4 for v in groups.values()):
        raise AnalysisError("incomplete quartet")
    all4 = sum(all(q[i] == keys[i]["labels"]["queue"] for i in v) for v in groups.values())
    return {
        "quartets": len(groups),
        "all_four_correct": all4,
        "all_four_pp": _pp(all4, len(groups)),
    }


def invariance(keys: dict, q: dict) -> dict:
    """Truth-preserving presentation twins: how often the decoded answer changes."""
    by = {tuple(k["factors"][f] for f in xd.FACTORS): i for i, k in keys.items()}
    out = {}
    for factor in ("clause_order", "entry_order", "wording"):
        n = changed = 0
        for i, k in keys.items():
            f = k["factors"]
            if f[factor] != 0:
                continue
            j = by[tuple({**f, factor: 1}[g] for g in xd.FACTORS)]
            n += 1
            changed += q[i] != q[j]
        out[factor] = {"twins": n, "answer_changed": changed, "changed_pp": _pp(changed, n)}
    return out


def levels(keys: dict, q: dict) -> dict:
    """Overall answer rates that separate fixed preferences (queue, letter, branch, clause,
    entry) and position-specific accuracy over ALL prompts."""
    n = len(keys)
    tally = Counter()
    for i, k in keys.items():
        queue, d, f = q[i], k["derived"], k["factors"]
        if queue == "invalid":
            continue
        tally["queue_B"] += queue == "B"
        tally["letter_E"] += xd.CODE[f["codebook"]][queue] == "E"
        tally["agreement_branch"] += queue == d["agree_queue"]
        tally["first_clause_queue"] += queue == d["first_clause_queue"]
        tally["first_codebook_entry"] += queue == d["first_entry_queue"]
        correct = queue == k["labels"]["queue"]
        tally["correct_requested_first"] += correct and d["requested_first"]
        tally["correct_requested_second"] += correct and not d["requested_first"]
    out = {
        f"rate_{t}": {"count": tally[t], "of": n, "pp": _pp(tally[t], n)}
        for t in (
            "queue_B",
            "letter_E",
            "agreement_branch",
            "first_clause_queue",
            "first_codebook_entry",
        )
    }
    for t in ("correct_requested_first", "correct_requested_second"):
        out[t] = {"count": tally[t], "of": n // 2, "pp": _pp(tally[t], n // 2)}
    return out


def study_b(data: dict, letters: dict[str, str | None]) -> dict:
    keys, q = data["keys"], bind(data, letters)
    order, swaps = data["order"], data["swaps"]
    eq = [m for m in order if m["same_status"]]
    diff = [m for m in order if not m["same_status"]]
    if len(eq) != len(keys) // 4 or len({m["name_pair"] for m in eq}) != xd.N_PAIRS:
        raise AnalysisError("equal-status subset is incomplete")
    states = Counter(q.values())
    return {
        "label": "xm1 Study B: one configuration, one outcome type",
        "dataset_digest": data["manifest"]["dataset_digest"],
        "overall": {
            "prompts": len(q),
            "states": dict(sorted(states.items())),
            "valid": len(q) - states["invalid"],
            "strict_correct": sum(q[i] == k["labels"]["queue"] for i, k in keys.items()),
        },
        "levels": levels(keys, q),
        "primary": primary(eq, q),
        "stratified_primary": stratified(eq, q),
        "queue_B_contrast_equal_status": queue_B_contrast(eq, q),
        "letter_E_contrast_equal_status": letter_E_contrast(eq, q),
        "controls": {
            "different_status_order_swaps_fixed_request": {
                "accuracy": accuracy(diff, q),
                "L_contrast": contrast(diff, q, _is_L),
            },
            "different_status_request_swaps_must_flip": request_swaps(
                [s for s in swaps if not s["same_status"]], q
            ),
            "equal_status_request_swaps_must_not_flip": request_swaps(
                [s for s in swaps if s["same_status"]], q
            ),
            "quartets_different_status": quartets(keys, q, same_status=False),
            "quartets_equal_status": quartets(keys, q, same_status=True),
        },
        "invariance_truth_preserving_twins": invariance(keys, q),
    }


def restrict(data: dict, ids: set[str]) -> dict:
    """The same data restricted to a closed subset (e.g. the generated-answer subset)."""
    keys = {i: k for i, k in data["keys"].items() if i in ids}
    order = [m for m in data["order"] if m["first"] in ids and m["second"] in ids]
    swaps = [s for s in data["swaps"] if s["first"] in ids and s["second"] in ids]
    if len(order) * 2 != len(keys) or len(swaps) * 2 != len(keys):
        raise AnalysisError("subset is not closed under order and request swaps")
    return {**data, "keys": keys, "order": order, "swaps": swaps}


def study_b_subset(data: dict, letters: dict[str, str | None], ids: set[str]) -> dict:
    sub = restrict(data, ids)
    keys, q = sub["keys"], bind(sub, letters)
    eq = [m for m in sub["order"] if m["same_status"]]
    return {
        "prompts": len(keys),
        "primary": primary(eq, q),
        "different_status_request_swaps_must_flip": request_swaps(
            [s for s in sub["swaps"] if not s["same_status"]], q
        ),
    }


def crosstab(a: dict[str, str | None], b: dict[str, str | None]) -> dict:
    """First-token versus generated (or any two outcome types) on the same IDs."""
    if set(a) != set(b):
        raise AnalysisError("outcome sets cover different IDs")
    t = Counter((a[i] or "invalid", b[i] or "invalid") for i in a)
    same = sum(v for (x, y), v in t.items() if x == y)
    return {
        "n": len(a),
        "table": {f"{x}|{y}": v for (x, y), v in sorted(t.items())},
        "identical": same,
    }


def agreement_with(letters: dict[str, str | None], preds: dict[str, str]) -> dict:
    n = len(letters)
    same = sum(letters[i] == preds[i] for i in letters)
    return {"n": n, "agree": same, "agree_pp": _pp(same, n)}


# ---------------------------------------------------------------- Study A (pos1 estimand)


def study_a_queues(keys: dict, letters: dict[str, str | None]) -> dict[str, str]:
    if set(letters) != set(keys):
        raise AnalysisError("outcomes do not cover exactly the pos1 inputs")
    out = {}
    for i, k in keys.items():
        letter = letters[i]
        cb = k["case"]["codebook"]
        out[i] = (
            "invalid"
            if letter is None
            else next(q for q, c in CODEBOOKS[cb].items() if c == letter)
        )
    return out


def study_a(data: dict, q: dict[str, str]) -> dict:
    """The frozen pos1 analysis (`position_analysis.analyse`) for ANY configuration: same
    helpers, same subsets, same estimand; only the Qwen-specific token-ID binding is
    replaced by model-agnostic letters. Tested to reproduce pos1's frozen analysis.json."""
    keys, order, swaps = data["keys"], data["order"], data["swaps"]
    pa.check_matches(order, keys, policy=None, per_pair=128)
    prim = [m for m in order if m["primary"]]
    pa.check_matches(prim, keys, policy=1, per_pair=32)
    p = pa.effect(prim, q, keys)
    nums = [p["pairs"][j]["numerator"] for j in sorted(p["pairs"], key=int)]
    loo = {
        j: round(sum(p["pairs"][k]["effect_pp"] for k in p["pairs"] if k != j) / 7, 4)
        for j in sorted(p["pairs"], key=int)
    }
    eq0 = [m for m in order if m["same_status"] and m["policy"] == 0]
    diff = [m for m in order if not m["same_status"]]
    names = {
        str(k["name_pair"]): f"{k['presentation']['x_name']}/{k['presentation']['y_name']}"
        for k in keys.values()
    }
    return {
        "dataset_digest": data["manifest"]["dataset_digest"],
        "name_pairs": dict(sorted(names.items(), key=lambda kv: int(kv[0]))),
        "overall": {
            "prompts": len(q),
            "states": dict(sorted(Counter(q.values()).items())),
            "strict_correct": sum(q[i] == k["labels"]["queue"] for i, k in keys.items()),
        },
        "primary": {
            **p,
            "rates": pa.position_rates(prim, q, keys),
            "quartets": pa.quartets(prim, q),
            "leave_one_pair_out_pp": loo,
            "sign_flip_sensitivity": {**pa.sign_flip(nums), "numerators": nums},
        },
        "secondary": {
            "identical_report_vectors": pa.effect(
                [m for m in prim if m["identical_reports"]], q, keys
            ),
            "different_vectors_same_status": pa.effect(
                [m for m in prim if not m["identical_reports"]], q, keys
            ),
            "both_agree_true_B": pa.effect([m for m in prim if m["true_queue"] == "B"], q, keys),
            "both_disagree_true_A": pa.effect([m for m in prim if m["true_queue"] == "A"], q, keys),
            "other_policy_P0": {
                **pa.effect(eq0, q, keys),
                "rates": pa.position_rates(eq0, q, keys),
            },
            "codebook_0": pa.effect([m for m in prim if m["codebook"] == 0], q, keys),
            "codebook_1": pa.effect([m for m in prim if m["codebook"] == 1], q, keys),
            "request_swaps_same_status": {
                f"P{pol}": pa.swap_summary(
                    [s for s in swaps if s["same_status"] and s["policy"] == pol], q, keys
                )
                for pol in (0, 1)
            },
            "positive_control_different_status": {
                f"P{pol}": {
                    "order_swaps_fixed_request": {
                        **pa.effect([m for m in diff if m["policy"] == pol], q, keys),
                        "rates": pa.position_rates(
                            [m for m in diff if m["policy"] == pol], q, keys
                        ),
                    },
                    "request_swaps_fixed_order_must_flip": pa.swap_summary(
                        [s for s in swaps if not s["same_status"] and s["policy"] == pol], q, keys
                    ),
                }
                for pol in (0, 1)
            },
        },
    }
