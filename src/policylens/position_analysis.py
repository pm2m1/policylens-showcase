"""pos1 analysis: fixed-request record-order effect, controls, report and figure.

Standard library only; recomputable from saved winners. Sign convention (frozen in the spec):
delta_X = b(XY, X) - b(YX, X) and delta_Y = b(YX, Y) - b(XY, Y), i.e. requested-first minus
requested-second for both requests; b = 1 when the winner decodes to queue B. Invalid winners
stay in every denominator. Pair effects are means of 32 matched comparisons; the primary
estimate is the equally weighted mean of the 8 pair effects. The sign-flip value is a
sensitivity calculation whose exchangeability assumption the design does not establish.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from policylens.oracle import CODEBOOKS
from policylens.position_study import DATA_FILES, file_sha, load

LETTERS = {36: "E", 37: "F"}
STATES = ("A", "B", "invalid")


class AnalysisError(ValueError):
    pass


def decode(winner_id: int, codebook: int) -> str:
    letter = LETTERS.get(winner_id)
    if letter is None:
        return "invalid"
    return next(q for q, c in CODEBOOKS[codebook].items() if c == letter)


def bind(data: dict, records: list[dict]) -> dict[str, str]:
    """Decoded queue per input; refuses missing, duplicate, extra or stale predictions."""
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)):
        raise AnalysisError("duplicate predictions")
    if set(ids) != set(data["keys"]):
        raise AnalysisError("predictions do not cover exactly the dataset inputs")
    out = {}
    for r in records:
        key = data["keys"][r["id"]]
        if r["prompt_sha256"] != key["prompt_sha256"]:
            raise AnalysisError(f"{r['id']}: prediction bound to a different prompt (stale)")
        if r["winner_letter"] != LETTERS.get(r["winner_id"]):
            raise AnalysisError(f"{r['id']}: winner letter inconsistent with winner ID")
        out[r["id"]] = decode(r["winner_id"], key["case"]["codebook"])
    return out


def check_matches(rows: list[dict], keys: dict, *, policy: int | None, per_pair: int | None):
    seen = set()
    for m in rows:
        pair = frozenset((m["first"], m["second"]))
        if pair in seen:
            raise AnalysisError(f"duplicate or reversed duplicate comparison {m['first']}")
        seen.add(pair)
        a, b = keys[m["first"]], keys[m["second"]]
        if not a["descriptors"]["requested_first"] or b["descriptors"]["requested_first"]:
            raise AnalysisError(f"{m['first']}: comparison not oriented requested-first")
        if a["case"]["requested"] != b["case"]["requested"] or a["case"] != b["case"]:
            raise AnalysisError(f"{m['first']}: order match changes more than the order")
        if policy is not None and a["case"]["policy"] != policy:
            raise AnalysisError(f"{m['first']}: wrong policy for this analysis")
    if per_pair is not None:
        counts = Counter(m["name_pair"] for m in rows)
        if len(counts) != 8 or set(counts.values()) != {per_pair}:
            raise AnalysisError(f"missing comparisons: per-pair counts {dict(counts)}")


def sign_flip(numerators: list[int]) -> dict:
    """Exact enumeration of all 2^n sign masks of integer pair numerators (equality counts
    as extreme; zero numerators keep duplicate masks)."""
    observed = abs(sum(numerators))
    masks = list(product((1, -1), repeat=len(numerators)))
    count = sum(abs(sum(s * x for s, x in zip(m, numerators, strict=True))) >= observed
                for m in masks)  # fmt: skip
    return {"count": count, "masks": len(masks), "p": f"{count}/{len(masks)}"}


def _pp(values: list[int]) -> float | None:
    return round(100 * sum(values) / len(values), 4) if values else None


def effect(rows: list[dict], q: dict, keys: dict, n_pairs: int = 8) -> dict:
    """Order-reversal effect over a set of oriented comparisons, pair-weighted."""
    by_pair: dict[int, list] = defaultdict(list)
    trans = Counter()
    for m in rows:
        a, b = q[m["first"]], q[m["second"]]
        by_pair[str(m["name_pair"])].append((m, (a == "B") - (b == "B")))
        trans[(a, b)] += 1
    pairs = {}
    for j in sorted(by_pair, key=int):
        items = by_pair[j]
        num = sum(d for _, d in items)
        role = {r: [d for m, d in items if m["requested_role"] == r] for r in ("X", "Y")}
        pairs[j] = {
            "n": len(items),
            "numerator": num,
            "effect_pp": round(100 * num / len(items), 4),
            "delta_X_mean_pp": _pp(role["X"]),
            "delta_Y_mean_pp": _pp(role["Y"]),
        }  # fmt: skip
    n = len(rows)
    est = sum(p["effect_pp"] for p in pairs.values()) / len(pairs) if pairs else None
    table = {f"{a}->{b}": trans[(a, b)] for a, b in product(STATES, STATES)}
    decomposition = (trans[("B", "A")] - trans[("A", "B")] + trans[("B", "invalid")]
                     - trans[("invalid", "B")])  # fmt: skip
    flips = trans[("A", "B")] + trans[("B", "A")]
    return {
        "comparisons": n,
        "pairs": pairs,
        "estimate_pp": round(est, 4) if est is not None else None,
        "unweighted_mean_delta_pp": round(
            100 * sum(d for v in by_pair.values() for _, d in v) / n, 4
        )
        if n
        else None,  # fmt: skip
        "transitions_first_to_second": table,
        "decomposition_numerator": decomposition,
        "decomposition_pp": round(100 * decomposition / n, 4) if n else None,
        "genuine_AB_flips": flips,
        "genuine_AB_flip_rate_pp": round(100 * flips / n, 4) if n else None,
        "B_to_invalid_minus_invalid_to_B": trans[("B", "invalid")] - trans[("invalid", "B")],
    }


def position_rates(rows: list[dict], q: dict, keys: dict) -> dict:
    out = {}
    for side in ("first", "second"):
        ids = [m[side] for m in rows]
        c = Counter(q[i] for i in ids)
        out[side] = {
            "n": len(ids),
            **{s: c[s] for s in STATES},
            "correct": sum(q[i] == keys[i]["labels"]["queue"] for i in ids),
        }
    out["both_correct"] = sum(
        q[m["first"]] == keys[m["first"]]["labels"]["queue"]
        and q[m["second"]] == keys[m["second"]]["labels"]["queue"]
        for m in rows
    )
    return out


def quartets(rows: list[dict], q: dict) -> dict:
    groups: dict[tuple, dict] = defaultdict(dict)
    for m in rows:
        d = (q[m["first"]] == "B") - (q[m["second"]] == "B")
        groups[(m["name_pair"], m["pattern"], m["policy"], m["codebook"])][m["requested_role"]] = d
    values = [(g["X"] + g["Y"]) / 2 for g in groups.values() if set(g) == {"X", "Y"}]
    if len(values) != len(groups):
        raise AnalysisError("a quartet lacks one of its two request-specific comparisons")
    return {
        "groups": len(values),
        "mean_pp": round(100 * sum(values) / len(values), 4) if values else None,
        "distribution": {str(k): v for k, v in sorted(Counter(values).items())},
        "delta_X_distribution": dict(sorted(Counter(str(g["X"]) for g in groups.values()).items())),
        "delta_Y_distribution": dict(sorted(Counter(str(g["Y"]) for g in groups.values()).items())),
    }


def swap_summary(rows: list[dict], q: dict, keys: dict) -> dict:
    """Request swaps at a fixed order (first = requested record displayed first)."""
    trans = Counter((q[s["first"]], q[s["second"]]) for s in rows)
    return {
        "swaps": len(rows),
        "transitions_first_to_second": {
            f"{a}->{b}": trans[(a, b)] for a, b in product(STATES, STATES)
        },
        "both_correct": sum(
            q[s["first"]] == keys[s["first"]]["labels"]["queue"]
            and q[s["second"]] == keys[s["second"]]["labels"]["queue"]
            for s in rows
        ),  # fmt: skip
        "answer_changed_both_valid": sum(
            q[s["first"]] != q[s["second"]] and "invalid" not in (q[s["first"]], q[s["second"]])
            for s in rows
        ),
        "B_difference_pp": round(
            100 * sum((q[s["first"]] == "B") - (q[s["second"]] == "B") for s in rows) / len(rows), 4
        )
        if rows
        else None,  # fmt: skip
    }


def analyse(run: Path, records: list[dict]) -> dict:
    files = {n: file_sha(run / n) for n in DATA_FILES}  # hashes checked BEFORE parsing
    if files != json.loads((run / "manifest.json").read_text())["files_sha256"]:
        raise AnalysisError("dataset files differ from their manifest (stale)")
    data = load(run)
    keys, q = data["keys"], bind(data, records)
    order = data["order"]
    check_matches(order, keys, policy=None, per_pair=128)
    prim = [m for m in order if m["primary"]]
    check_matches(prim, keys, policy=1, per_pair=32)
    if len(prim) != 256 or not all(m["same_status"] for m in prim):
        raise AnalysisError("primary subset is not the 256 equal-status P=1 comparisons")
    p = effect(prim, q, keys)
    if p["decomposition_numerator"] != sum(x["numerator"] for x in p["pairs"].values()):
        raise AnalysisError("decomposition does not equal the summed deltas")
    quart = quartets(prim, q)
    if quart["mean_pp"] != p["unweighted_mean_delta_pp"]:
        raise AnalysisError("quartet average differs from the paired average")
    nums = [p["pairs"][j]["numerator"] for j in sorted(p["pairs"], key=int)]
    loo = {j: round(sum(p["pairs"][k]["effect_pp"] for k in p["pairs"] if k != j) / 7, 4)
           for j in sorted(p["pairs"], key=int)}  # fmt: skip
    eq0 = [m for m in order if m["same_status"] and m["policy"] == 0]
    diff = [m for m in order if not m["same_status"]]
    swaps = data["swaps"]
    names = {}
    for k in keys.values():
        names[str(k["name_pair"])] = f"{k['presentation']['x_name']}/{k['presentation']['y_name']}"
    return {
        "label": "pos1 behavioural results of ONE frozen configuration (Qwen3-4B, template 1)",
        "dataset_digest": data["manifest"]["dataset_digest"],
        "name_pairs": dict(sorted(names.items(), key=lambda kv: int(kv[0]))),
        "overall": {
            "prompts": len(q),
            "states": dict(sorted(Counter(q.values()).items())),
            "strict_correct": sum(q[i] == k["labels"]["queue"] for i, k in keys.items()),
        },
        "primary": {
            **p,
            "rates": position_rates(prim, q, keys),
            "quartets": quart,
            "leave_one_pair_out_pp": loo,
            "sign_flip_sensitivity": {**sign_flip(nums), "numerators": nums},
        },
        "secondary": {
            "identical_report_vectors": effect(
                [m for m in prim if m["identical_reports"]], q, keys
            ),
            "different_vectors_same_status": effect(
                [m for m in prim if not m["identical_reports"]], q, keys
            ),
            "both_agree_true_B": effect([m for m in prim if m["true_queue"] == "B"], q, keys),
            "both_disagree_true_A": effect([m for m in prim if m["true_queue"] == "A"], q, keys),
            "other_policy_P0": {**effect(eq0, q, keys), "rates": position_rates(eq0, q, keys)},
            "codebook_0": effect([m for m in prim if m["codebook"] == 0], q, keys),
            "codebook_1": effect([m for m in prim if m["codebook"] == 1], q, keys),
            "request_swaps_same_status": {
                f"P{pol}": swap_summary(
                    [s for s in swaps if s["same_status"] and s["policy"] == pol], q, keys
                )  # fmt: skip
                for pol in (0, 1)
            },
            "positive_control_different_status": {
                f"P{pol}": {
                    "order_swaps_fixed_request": {
                        **effect([m for m in diff if m["policy"] == pol], q, keys),
                        "rates": position_rates([m for m in diff if m["policy"] == pol], q, keys),
                    },
                    "request_swaps_fixed_order_must_flip": swap_summary(
                        [s for s in swaps if not s["same_status"] and s["policy"] == pol], q, keys
                    ),
                }
                for pol in (0, 1)
            },
        },
    }


# ---------------------------------------------------------------- report and figure


def _tt(table: dict) -> list[str]:
    rows = ["| first \\ second | A | B | invalid |", "|---|---|---|---|"]
    for a in STATES:
        rows.append(f"| {a} | " + " | ".join(str(table[f"{a}->{b}"]) for b in STATES) + " |")
    return rows


def report_markdown(r: dict, manifest: dict, outcome: dict) -> str:
    p = r["primary"]
    rates, sf = p["rates"], p["sign_flip_sensitivity"]
    L = ["# pos1 fixed-request record-order study: results", "",
         r["label"] + ". Behaviour of next-token winners only; no mechanism, no claim about "
         "generated answers, no generalisation to other models or wordings.", "",
         f"Freeze commit `{manifest['provenance']['freeze_commit']}`; spec "
         f"`{manifest['provenance']['spec_sha256'][:12]}`; dataset `{r['dataset_digest'][:12]}`.",
         "", "## Primary: equal agreement status, agreement -> B (P=1)", "",
         f"- Comparisons: {p['comparisons']} (32 per name pair, 8 pairs).",
         f"- **Estimate (mean of 8 pair effects): {p['estimate_pp']:+.2f} percentage points** "
         "(positive = queue B more frequent when the requested record is displayed first).",
         f"- Paired average {p['unweighted_mean_delta_pp']:+.2f} pp; quartet average "
         f"{p['quartets']['mean_pp']:+.2f} pp; decomposition "
         f"[N(B,A) - N(A,B) + N(B,inv) - N(inv,B)] / 256 = {p['decomposition_numerator']}/256 = "
         f"{p['decomposition_pp']:+.2f} pp.",
         f"- Gross genuine A<->B flips: {p['genuine_AB_flips']}/256 "
         f"({p['genuine_AB_flip_rate_pp']:.2f}%); net B<->invalid contribution "
         f"{p['B_to_invalid_minus_invalid_to_B']:+d}.",
         f"- Requested first: A {rates['first']['A']}, B {rates['first']['B']}, invalid "
         f"{rates['first']['invalid']}, correct {rates['first']['correct']}/256. Requested "
         f"second: A {rates['second']['A']}, B {rates['second']['B']}, invalid "
         f"{rates['second']['invalid']}, correct {rates['second']['correct']}/256. Both "
         f"correct: {rates['both_correct']}/256.",
         f"- Sign-flip sensitivity (assumes independent sign symmetry under the null, which "
         f"the design does not establish): {sf['count']}/{sf['masks']}.", "",
         "Transitions (rows requested-first, columns requested-second):", "",
         *_tt(p["transitions_first_to_second"]), "",
         "| Name pair (X/Y) | n | Pair effect (pp) | delta_X mean (pp) | delta_Y mean (pp) | "
         "Leave this pair out (pp) |", "|---|---|---|---|---|---|"]  # fmt: skip
    for j, v in p["pairs"].items():
        L.append(f"| {r['name_pairs'][j]} | {v['n']} | {v['effect_pp']:+.2f} | "
                 f"{v['delta_X_mean_pp']:+.2f} | {v['delta_Y_mean_pp']:+.2f} | "
                 f"{p['leave_one_pair_out_pp'][j]:+.2f} |")  # fmt: skip
    qd = p["quartets"]
    L += ["", f"Quartet effects (n={qd['groups']}): {qd['distribution']}; delta_X "
          f"{qd['delta_X_distribution']}; delta_Y {qd['delta_Y_distribution']}.", "",
          "## Secondary (reported separately; none pooled with the primary)", "",
          "| Subset | Comparisons | Estimate (pp) | Genuine flips | B<->invalid net |",
          "|---|---|---|---|---|"]  # fmt: skip
    s = r["secondary"]
    names = ("identical_report_vectors", "different_vectors_same_status", "both_agree_true_B",
             "both_disagree_true_A", "other_policy_P0", "codebook_0", "codebook_1")  # fmt: skip
    for name in names:
        e = s[name]
        net = e["B_to_invalid_minus_invalid_to_B"]
        L.append(f"| {name} | {e['comparisons']} | {e['estimate_pp']:+.2f} | "
                 f"{e['genuine_AB_flips']} | {net:+d} |")  # fmt: skip
    L += ["", "Request swaps at a fixed order, equal status (answer should stay):", ""]
    for pol, v in s["request_swaps_same_status"].items():
        L.append(f"- {pol}: {v['swaps']} swaps; both correct {v['both_correct']}; answer "
                 f"changed (both valid) {v['answer_changed_both_valid']}; B difference "
                 f"{v['B_difference_pp']:+.2f} pp; {v['transitions_first_to_second']}")  # fmt: skip
    L += ["", "Positive control, different agreement status:", ""]
    for pol, v in s["positive_control_different_status"].items():
        o, w = v["order_swaps_fixed_request"], v["request_swaps_fixed_order_must_flip"]
        L.append(f"- {pol}: order swaps (answer must stay) both correct "
                 f"{o['rates']['both_correct']}/{o['comparisons']}, genuine flips "
                 f"{o['genuine_AB_flips']}; request swaps (answer must flip) both correct "
                 f"{w['both_correct']}/{w['swaps']}, changed with both valid "
                 f"{w['answer_changed_both_valid']}.")  # fmt: skip
    L += ["", "## Run facts", "", "```json", json.dumps(outcome, indent=2, sort_keys=True), "```",
          ""]  # fmt: skip
    return "\n".join(L)


def figure_svg(r: dict) -> str:
    """Per-pair plot: pair effect and both request-specific contrasts, in percentage points."""
    p = r["primary"]
    blue, orange, aqua, ink, ink2, grid = (
        "#257de0",
        "#f47230",
        "#00b894",
        "#191919",
        "#666666",
        "#e5e5e5",
    )
    W, left, plot_w, row_h, top = 780, 190, 480, 34, 104
    H = top + 8 * row_h + 70
    x = lambda v: left + plot_w * (v + 100) / 200  # noqa: E731
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         'font-family="Helvetica, Arial, sans-serif" role="img" aria-labelledby="t d">',
         '<title id="t">pos1: order-reversal effect on queue B by name pair</title>',
         '<desc id="d">Requested-first minus requested-second frequency of queue B, percentage '
         'points; see report.md for the table.</desc>',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="20" y="28" font-size="16" font-weight="bold" fill="{ink}">Order reversal '
         f'with the request fixed: estimate {p["estimate_pp"]:+.1f} pp (8 name pairs)</text>',
         f'<text x="20" y="48" font-size="12" fill="{ink2}">Qwen3-4B, template 1, equal agreement '
         'status, agreement -> B; B(requested first) - B(requested second); '
         'invalid counted as not B</text>']  # fmt: skip
    legend = (("Pair effect (n=32)", blue), ("Requested X only (n=16)", orange),
              ("Requested Y only (n=16)", aqua))  # fmt: skip
    for i, (label, color) in enumerate(legend):
        lx = 20 + i * 220
        s.append(f'<circle cx="{lx + 6}" cy="70" r="5" fill="{color}"/>')
        s.append(f'<text x="{lx + 16}" y="74" font-size="12" fill="{ink}">{label}</text>')
    bottom = top + 8 * row_h
    for t in range(-100, 101, 50):
        s.append(f'<line x1="{x(t)}" y1="{top - 10}" x2="{x(t)}" y2="{bottom}" '
                 f'stroke="{ink2 if t == 0 else grid}"/>')  # fmt: skip
        s.append(f'<text x="{x(t)}" y="{bottom + 16}" font-size="11" fill="{ink2}" '
                 f'text-anchor="middle">{t:+d}</text>')  # fmt: skip
    s.append(f'<line x1="{x(p["estimate_pp"]):.1f}" y1="{top - 10}" x2="{x(p["estimate_pp"]):.1f}" '
             f'y2="{bottom}" stroke="{blue}" stroke-dasharray="4 3"/>')  # fmt: skip
    for i, (j, v) in enumerate(p["pairs"].items()):
        cy = top + i * row_h + row_h / 2
        s.append(f'<text x="{left - 12}" y="{cy + 4}" font-size="12" fill="{ink}" '
                 f'text-anchor="end">{r["name_pairs"][j]}</text>')  # fmt: skip
        for val, color, dy in ((v["delta_X_mean_pp"], orange, -7), (v["delta_Y_mean_pp"], aqua, 7)):
            s.append(f'<circle cx="{x(val):.1f}" cy="{cy + dy}" r="4" fill="{color}" '
                     'stroke="#ffffff" stroke-width="2"/>')  # fmt: skip
        s.append(f'<circle cx="{x(v["effect_pp"]):.1f}" cy="{cy}" r="6" fill="{blue}" '
                 'stroke="#ffffff" stroke-width="2"/>')  # fmt: skip
        s.append(f'<text x="{left + plot_w + 12}" y="{cy + 4}" font-size="11" fill="{ink}">'
                 f'{v["effect_pp"]:+.1f} ({v["numerator"]:+d}/{v["n"]})</text>')  # fmt: skip
    s.append(
        f'<text x="{left + plot_w / 2}" y="{bottom + 34}" font-size="11" fill="{ink2}" '
        'text-anchor="middle">percentage points (dashed line: equally weighted estimate)</text>'
    )
    s.append(
        f'<text x="20" y="{H - 10}" font-size="11" fill="{ink2}">One deterministic model '
        "configuration; prompts and pairs are not independent samples.</text>"
    )
    s.append("</svg>")
    return "\n".join(s) + "\n"


def write_outputs(run: Path, pilot_dir: Path, out: Path) -> dict:
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    records = [json.loads(x) for x in (pilot_dir / "predictions.jsonl").read_text().splitlines()]
    manifest = json.loads((pilot_dir / "run_manifest.json").read_text())
    outcome = json.loads((pilot_dir / "run_outcome.json").read_text())
    result = analyse(run, records)
    out.mkdir(parents=True)
    (out / "analysis.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (out / "report.md").write_text(report_markdown(result, manifest, outcome))
    (out / "figure_pair_effects.svg").write_text(figure_svg(result))
    return result


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
