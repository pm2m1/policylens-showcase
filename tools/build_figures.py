"""Build the README figures as plain SVG from the showcase's verified files.

    python3 tools/build_figures.py           # write figures/*.svg
    python3 tools/build_figures.py --check   # exit 1 if any figure is not current

Data figures read only results/verified_metrics.json and examples/worked_example.json (plus
the regenerated Study A prompts for the worked example). Diagrams draw the implemented
pipeline and design. Standard library only; deterministic output.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from policylens_showcase import core

FIG = ROOT / "figures"
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
INK, INK2, GRID, SURFACE, PANEL = "#191919", "#666666", "#e5e5e5", "#ffffff", "#f6f7f9"
BLUE, BLUE_DARK, BLUE_LIGHT = "#257de0", "#1757ac", "#cce3fd"
ORANGE, ORANGE_LIGHT = "#f47230", "#fde3d6"
GRAY, GRAY_INK = "#c4c4c4", "#8a8a8a"
DISPLAY = {"qwen3-4b": "Qwen3-4B", "qwen3-8b": "Qwen3-8B", "mistral-7b": "Mistral-7B"}
W = 880


def t(x, y, s, size=13, fill=INK, anchor="start", weight="normal", family=FONT, extra=""):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
        f'text-anchor="{anchor}" font-weight="{weight}" font-family="{family}"{extra}>'
        f"{escape(str(s))}</text>"
    )


def rect(x, y, w, h, fill, rx=0, stroke="none", sw=1, extra=""):
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{extra}/>'
    )


def line(x1, y1, x2, y2, stroke=GRID, sw=1, extra=""):
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{stroke}" stroke-width="{sw}"{extra}/>'
    )


def svg(width, height, title, desc, body):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">\n'
        f'<title id="title">{escape(title)}</title>\n<desc id="desc">{escape(desc)}</desc>\n'
        '<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" '
        'patternTransform="rotate(45)"><rect width="6" height="6" fill="#d9d9d9"/>'
        '<line x1="0" y1="0" x2="0" y2="6" stroke="#9a9a9a" stroke-width="2"/></pattern>'
        '<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
        f'fill="{INK2}"/></marker></defs>\n'
        + rect(0.5, 0.5, width - 1, height - 1, SURFACE, rx=10, stroke=GRID)
        + "\n"
        + "\n".join(body)
        + "\n</svg>\n"
    )


def reported(m, model, study):
    v = m["models"][model]
    return v[study]["by_outcome"][v["reported_outcome"]]


# ------------------------------------------------------------------------------ architecture


def architecture(m) -> str:
    stages = [
        (
            "Synthetic dataset generation",
            "xm1_design.build, position_study.build",
            "Seeded and deterministic: 2,048 + 32,768 prompts from frozen name selections",
            True,
        ),
        (
            "Ground-truth reference oracle",
            "oracle.py, xm1_design.oracle, parse + answer_from_text",
            "The rule applied directly; every prompt is also parsed back from its text",
            True,
        ),
        (
            "Controlled prompt interventions",
            "matches, presentation_twin",
            "Matched pairs that differ in one presentation line, plus request swaps",
            True,
        ),
        (
            "Pinned model inference",
            "xm1_runner, xm1_backends (research repository only)",
            "3 checkpoints at pinned revisions; CUDA float32, batch 32, greedy decoding",
            False,
        ),
        (
            "Outcome parsing and validation",
            "xm1_scoring, validation gates",
            "Strict and spacing-variant first token; strict and lenient generated parse",
            True,
        ),
        (
            "Matched behavioural analysis",
            "xm1_analysis.study_a, xm1_analysis.study_b",
            "Exact-fraction estimands, name-pair effects, decomposition identity",
            True,
        ),
        (
            "Verified results and visualization",
            "registered files, policylens_showcase verify",
            "18 registered analysis files; recomputed offline here from recorded outcomes",
            True,
        ),
    ]
    x0, bw, bh, gap, top = 40, 560, 58, 22, 84
    body = [
        t(40, 36, "PolicyLens pipeline as implemented", 18, weight="bold"),
        t(
            40,
            58,
            "Solid boxes run in this showcase; the dashed stage ran once, in the original "
            "study, and is not repeated here.",
            12,
            INK2,
        ),
    ]
    for i, (name, code, what, here) in enumerate(stages):
        y = top + i * (bh + gap)
        dash = "" if here else ' stroke-dasharray="5 4"'
        fill = PANEL if here else SURFACE
        body.append(
            rect(x0, y, bw, bh, fill, rx=8, stroke=BLUE if here else GRAY_INK, sw=1.5, extra=dash)
        )
        body.append(t(x0 + 16, y + 22, f"{i + 1}. {name}", 14, weight="bold"))
        body.append(t(x0 + 16, y + 42, code, 11.5, INK2, family=MONO))
        body.append(t(x0 + bw + 24, y + 24, what[:62], 12, INK))
        if len(what) > 62:
            cut = what[:62].rfind(" ")
            body[-1] = t(x0 + bw + 24, y + 24, what[:cut], 12, INK)
            body.append(t(x0 + bw + 24, y + 41, what[cut + 1 :], 12, INK))
        if i < len(stages) - 1:
            body.append(
                line(
                    x0 + bw / 2,
                    y + bh + 2,
                    x0 + bw / 2,
                    y + bh + gap - 2,
                    INK2,
                    1.5,
                    ' marker-end="url(#arrow)"',
                )
            )
    h = top + len(stages) * (bh + gap) + 10
    width = 1010
    return svg(
        width,
        h,
        "PolicyLens pipeline",
        "Seven stages from synthetic dataset generation to verified results. All stages "
        "except pinned model inference run offline in this showcase.",
        body,
    )


# ------------------------------------------------------------------------- experimental design


def design(m) -> str:
    body = [
        t(
            40,
            36,
            "One rule, one correct answer, presentation changed one line at a time",
            18,
            weight="bold",
        ),
        t(
            40,
            58,
            "Prompt abbreviated. Swapping a presentation line never changes the correct answer; "
            "the oracle checks this on the rendered text.",
            12,
            INK2,
        ),
    ]
    lines = [
        ("This is a synthetic queue-assignment task. ...", None),  # abbreviated
        ("- Hollyhock: report one = YES; report two = YES", "record order"),
        ("- Tarragon: report one = NO; report two = NO", "record order"),
        ("The record in question is Hollyhock.", "request (positive control)"),
        ("Policy: [agree -> queue B] [disagree -> queue A]", "clause order (Study B)"),
        ("Codebook: [F for queue B] [E for queue A]", "entry order (Study B)"),
        ("Give only the code.  Answer:", None),
    ]
    x, y0, lh = 40, 92, 30
    body.append(rect(x, y0 - 22, 470, lh * len(lines) + 20, PANEL, rx=8, stroke=GRID))
    tags = {
        "record order": BLUE,
        "request (positive control)": ORANGE,
        "clause order (Study B)": BLUE_DARK,
        "entry order (Study B)": BLUE_DARK,
    }
    seen = set()
    for i, (s, tag) in enumerate(lines):
        y = y0 + i * lh
        body.append(t(x + 14, y, s, 12, INK, family=MONO))
        if tag and tag not in seen:
            seen.add(tag)
            span = 2 if tag == "record order" else 1
            yy = y - 15
            body.append(rect(x + 6, yy, 4, lh * span - 8, tags[tag], rx=2))
            body.append(
                line(
                    x + 470,
                    yy + (lh * span - 8) / 2,
                    x + 500,
                    yy + (lh * span - 8) / 2,
                    tags[tag],
                    1.5,
                )
            )
            body.append(t(x + 506, yy + (lh * span - 8) / 2 + 4, tag, 12.5, INK, weight="bold"))
    # study panels
    a, b = m["datasets"]["study_a"], m["datasets"]["study_b"]
    py = y0 + lh * len(lines) + 24
    panels = [
        (
            "Study A (2,048 prompts)",
            [
                "Reuses the 2,048 prompts of the earlier pos1 run",
                "8 name pairs x 16 report patterns x requested record",
                "x record order x policy x codebook",
                "Estimand: change in queue-B answers, requested first vs second",
                "(256 primary order comparisons, policy P1)",
                f"seed {a['seed']}, digest {a['dataset_digest'][:12]}...",
            ],
        ),
        (
            "Study B (32,768 prompts)",
            [
                "New fully crossed design",
                "16 name pairs x 16 report vectors x requested record",
                "x record order x policy x codebook x clause order",
                "x codebook-entry order x 2 wordings",
                "Estimand: change toward the first-listed clause's queue",
                f"(8,192 comparisons); seed {b['seed']}, digest {b['dataset_digest'][:12]}...",
            ],
        ),
    ]
    for j, (title, rows) in enumerate(panels):
        px = 40 + j * 410
        body.append(rect(px, py, 390, 52 + 19 * len(rows), SURFACE, rx=8, stroke=BLUE, sw=1.2))
        body.append(t(px + 14, py + 22, title, 14, weight="bold"))
        for k, r in enumerate(rows):
            body.append(t(px + 14, py + 44 + 19 * k, r, 12, INK2 if k == len(rows) - 1 else INK))
    h = py + 52 + 19 * 6 + 24
    return svg(
        W,
        h,
        "Experimental design",
        "A prompt with two records, a request, a policy and a codebook. Record order is "
        "varied in both studies; clause order, codebook-entry order and wording only in "
        "Study B. Swapping the requested record is the positive control.",
        body,
    )


# ------------------------------------------------------------------------- effects (dot plot)


def effects(m) -> str:
    body = [
        t(40, 36, "Measured order effects (registered primary estimates)", 18, weight="bold"),
        t(
            40,
            58,
            "Filled dot: estimate; rings: individual name pairs. Percentage points; the two "
            "studies measure different estimands, so their axes differ.",
            12,
            INK2,
        ),
    ]
    panels = [
        ("A", "Study A: requested record first raises queue B", "256 comparisons per checkpoint"),
        (
            "B",
            "Study B: shift toward the first-listed policy clause's queue",
            "8,192 comparisons per checkpoint",
        ),
    ]
    y = 96
    lx, px0, px1 = 40, 190, 660
    for study, title, n in panels:
        vals = [reported(m, k, study)["primary_estimate_pp"] for k in core.MODELS]
        pairs = [
            v for k in core.MODELS for v in reported(m, k, study)["name_pair_effects_pp"].values()
        ]
        span = max(pairs + vals) - min(0, *pairs, *vals)
        step = 10 if span > 40 else 5
        lo = min(0, math.floor(min(pairs + vals) / step) * step)
        hi = math.ceil(max(pairs + vals) / step) * step

        def sx(v, lo=lo, hi=hi):
            return px0 + (v - lo) / (hi - lo) * (px1 - px0)

        body.append(t(lx, y, title, 14, weight="bold"))
        body.append(t(lx, y + 18, n, 11.5, INK2))
        top = y + 34
        rows_h = 44 * len(core.MODELS)
        for g in range(int(lo), int(hi) + 1, step):
            body.append(
                line(
                    sx(g),
                    top,
                    sx(g),
                    top + rows_h,
                    "#9a9a9a" if g == 0 else GRID,
                    1.2 if g == 0 else 1,
                )
            )
            body.append(t(sx(g), top + rows_h + 16, f"{g:+d}" if g else "0", 11, INK2, "middle"))
        body.append(t((px0 + px1) / 2, top + rows_h + 32, "percentage points", 11, INK2, "middle"))
        for r, k in enumerate(core.MODELS):
            rep = reported(m, k, study)
            cy = top + 22 + r * 44
            secondary = m["models"][k]["reported_outcome"] != "strict_first_token"
            body.append(t(lx, cy + 4, DISPLAY[k] + (" *" if secondary else ""), 13))
            for v in rep["name_pair_effects_pp"].values():
                body.append(
                    f'<circle cx="{sx(v):.1f}" cy="{cy:.1f}" r="4.5" fill="none" '
                    f'stroke="{BLUE}" stroke-width="1.2" opacity="0.75"/>'
                )
            body.append(
                f'<circle cx="{sx(rep["primary_estimate_pp"]):.1f}" cy="{cy:.1f}" r="7" '
                f'fill="{BLUE_DARK}" stroke="{SURFACE}" stroke-width="2"/>'
            )
            body.append(
                t(
                    px1 + 24,
                    cy + 4,
                    f"{rep['primary_estimate_pp']:+.2f} pp  "
                    f"({rep['primary_numerator']:,}/{rep['primary_comparisons']:,})",
                    12.5,
                    INK,
                    weight="bold",
                )
            )
        y = top + rows_h + 62
    body.append(
        t(
            40,
            y - 6,
            "* Mistral-7B: registered secondary (spacing-variant) first-token "
            "outcome. Its strict outcome was invalid on every prompt and gives no "
            "estimate.",
            11.5,
            INK2,
        )
    )
    body.append(
        t(
            40,
            y + 12,
            "Not accuracy gains, not effects of model size or family: one "
            "configuration per checkpoint, curated name pairs.",
            11.5,
            INK2,
        )
    )
    return svg(
        W,
        y + 30,
        "Order effects in Study A and Study B",
        "Dot plot of the registered primary estimates for three checkpoints. Study A: "
        "Qwen3-4B +49.22, Qwen3-8B +17.58, Mistral-7B +46.09 percentage points. Study B: "
        "+11.95, +4.55, +4.22.",
        body,
    )


# ---------------------------------------------------------------------- accuracy composition


def accuracy(m) -> str:
    body = [
        t(40, 36, "Study B answers: correct, wrong code, or invalid", 18, weight="bold"),
        t(
            40,
            58,
            "All 32,768 Study B prompts per checkpoint (reported first-token rule). A "
            "constant answer would score 50% correct.",
            12,
            INK2,
        ),
    ]
    x0, x1, y = 170, 740, 96
    legend = [
        ("correct", BLUE, None),
        ("wrong code", ORANGE, None),
        ("invalid", "url(#hatch)", None),
    ]
    lx = x0
    for name, fill, _ in legend:
        body.append(rect(lx, y - 10, 12, 12, fill, rx=2))
        body.append(t(lx + 18, y, name, 12))
        lx += 110
    y += 26
    for k in core.MODELS:
        rep = reported(m, k, "B")
        n = rep["prompts"]
        parts = [rep["correct"], rep["valid"] - rep["correct"], n - rep["valid"]]
        secondary = m["models"][k]["reported_outcome"] != "strict_first_token"
        body.append(t(40, y + 22, DISPLAY[k] + (" *" if secondary else ""), 13))
        cx = x0
        for c, (name, fill, _) in zip(parts, legend, strict=True):
            w = (x1 - x0) * c / n
            if w <= 0:
                continue
            body.append(rect(cx, y + 6, max(w - 2, 0.5), 26, fill, rx=3))
            pct = 100 * c / n
            if w > 64:
                color = SURFACE if fill != "url(#hatch)" else INK
                body.append(t(cx + 8, y + 24, f"{pct:.1f}%", 12, color, weight="bold"))
            cx += w
        body.append(t(x1 + 10, y + 24, f"{rep['correct']:,} correct", 11, INK2))
        y += 46
    body.append(
        line(
            x0 + (x1 - x0) / 2,
            116,
            x0 + (x1 - x0) / 2,
            y + 2,
            "#9a9a9a",
            1,
            ' stroke-dasharray="3 3"',
        )
    )
    body.append(t(x0 + (x1 - x0) / 2, y + 16, "50%", 11, INK2, "middle"))
    body.append(
        t(
            40,
            y + 40,
            "* Mistral-7B: spacing-variant rule (registered secondary). Under "
            "the strict rule all of its outputs are invalid.",
            11.5,
            INK2,
        )
    )
    body.append(
        t(
            40,
            y + 58,
            "Accuracy counts invalid outputs as wrong. Much of Qwen3-4B's lower "
            "accuracy reflects invalid output: 38.4% of its first tokens were not a code.",
            11.5,
            INK2,
        )
    )
    return svg(
        W,
        y + 76,
        "Study B accuracy",
        "Stacked bars of correct, wrong-code and invalid first tokens over 32,768 Study B "
        "prompts: Qwen3-4B 36.1% correct, Qwen3-8B 63.6%, Mistral-7B 62.6% (secondary "
        "rule).",
        body,
    )


# --------------------------------------------------------------------------------- validity


def validity(m) -> str:
    body = [
        t(40, 36, "Output validity depends on the outcome rule", 18, weight="bold"),
        t(
            40,
            58,
            "Share of first tokens that are a code letter. Strict: exactly the letter "
            "token (headline). Spacing variant: also the letter with a leading space.",
            12,
            INK2,
        ),
    ]
    x0, x1, y = 250, 660, 92
    for g in range(0, 101, 25):
        gx = x0 + (x1 - x0) * g / 100
        body.append(line(gx, y, gx, y + 3 * 88 + 6, GRID))
        body.append(t(gx, y + 3 * 88 + 22, f"{g}%", 11, INK2, "middle"))
    for k in core.MODELS:
        v = m["models"][k]
        body.append(t(40, y + 26, DISPLAY[k], 13.5, weight="bold"))
        for j, (rule, label) in enumerate(
            (
                ("strict_first_token", "strict (headline)"),
                ("variant_first_token", "spacing variant"),
            ),
        ):
            r = v["B"]["by_outcome"][rule]
            share = r["valid"] / r["prompts"]
            yy = y + 8 + j * 34
            body.append(t(130, yy + 15, label, 12, INK2))
            body.append(rect(x0, yy, x1 - x0, 20, PANEL, rx=4))
            if share > 0:
                fill = BLUE if j == 0 else BLUE_DARK
                body.append(rect(x0, yy, (x1 - x0) * share, 20, fill, rx=4))
            used = rule == v["reported_outcome"]
            body.append(
                t(
                    x1 + 12,
                    yy + 15,
                    f"{100 * share:.1f}%  ({r['valid']:,}/{r['prompts']:,})"
                    + ("  reported" if used else ""),
                    12,
                    INK,
                    weight="bold" if used else "normal",
                )
            )
        y += 88
    body.append(
        t(
            40,
            y + 46,
            "Study B, 32,768 prompts per checkpoint. For both Qwen checkpoints "
            "the two rules agree on every prompt.",
            11.5,
            INK2,
        )
    )
    body.append(
        t(
            40,
            y + 64,
            "Mistral-7B's strict outcome is 0% valid, so it gives no estimate "
            "(not a zero effect); its results use the registered secondary rule.",
            11.5,
            INK2,
        )
    )
    return svg(
        W + 60,
        y + 82,
        "Output validity",
        "Valid first-token share in Study B. Qwen3-4B 61.6% under both rules; Qwen3-8B "
        "100% under both; Mistral-7B 0% strict and 100% spacing variant.",
        body,
    )


# --------------------------------------------------------------------------- worked example


def worked(m) -> str:
    w = core.worked_example()
    rows, rs = w["rows"], w["rescored"]
    body = [
        t(40, 36, "Real example: the same question, two record orders", 18, weight="bold"),
        t(
            40,
            58,
            "Study A comparison om-pos1-n2-r12-qX-oXY-p1-k0. Prompts regenerated by the "
            "original code; answers are recorded first tokens from the original runs.",
            12,
            INK2,
        ),
    ]
    keep = (2, 3, 4, 5, 6)  # record lines, request, policy, codebook
    short = {
        5: "Policy: agree -> queue B; disagree -> queue A.",
        6: "Codebook: F for queue B, E for queue A.",
    }
    for j, r in enumerate(rows):
        px = 40 + j * 410
        lines = r["prompt"].split("\n")
        other = rows[1 - j]["prompt"].split("\n")
        head = "Hollyhock listed first" if j == 0 else "Hollyhock listed second"
        body.append(rect(px, 76, 390, 172, PANEL, rx=8, stroke=GRID))
        body.append(t(px + 14, 98, f"Prompt {j + 1}: {head}", 13.5, weight="bold"))
        yy = 122
        for i in keep:
            s = short.get(i, lines[i]).replace("report one = ", "").replace("; report two = ", "/")
            changed = lines[i] != other[i]
            if changed:
                body.append(rect(px + 8, yy - 14, 374, 20, BLUE_LIGHT, rx=4))
            body.append(
                t(px + 14, yy, s, 12, INK, family=MONO, weight="bold" if changed else "normal")
            )
            yy += 24
    body.append(
        t(
            40,
            270,
            "Correct answer for both prompts (reference oracle): F. Hollyhock's "
            "reports agree, and so do Tarragon's.",
            12.5,
            INK,
            weight="bold",
        )
    )
    y = 296
    body.append(t(40, y, "checkpoint", 12, INK2))
    body.append(t(260, y, "Prompt 1", 12, INK2))
    body.append(t(380, y, "Prompt 2", 12, INK2))
    body.append(t(500, y, "outcome rule", 12, INK2))
    body.append(line(40, y + 8, 840, y + 8))
    for i, k in enumerate(core.MODELS):
        rule = m["models"][k]["reported_outcome"]
        a, b = (rs[k][r["id"]][rule] for r in rows)
        yy = y + 32 + i * 28
        body.append(t(40, yy, DISPLAY[k], 13))
        for x, v in ((260, a), (380, b)):
            ok = v == "F"
            body.append(rect(x - 4, yy - 16, 92, 22, BLUE if ok else ORANGE, rx=4))
            body.append(
                t(x + 6, yy, f"{v}  {'correct' if ok else 'wrong'}", 12, SURFACE, weight="bold")
            )
        body.append(
            t(
                500,
                yy,
                "strict (headline)"
                if rule.startswith("strict")
                else "spacing variant (strict: invalid)",
                12,
                INK2,
            )
        )
    y = y + 32 + 3 * 28
    body.append(
        t(
            40,
            y,
            "Mistral-7B's generated text for prompt 2: \"E (Hollyhock's reports "
            'disagree)", which the prompt contradicts.',
            12,
            INK,
        )
    )
    ch = w["primary_changes"]
    body.append(
        t(
            40,
            y + 22,
            f"Illustrative, post-hoc selection (all three changed): only {ch[3]} of 256 "
            f"primary comparisons do ({ch[2]} two, {ch[1]} one, {ch[0]} none). Not "
            "representative, not randomly sampled.",
            11.5,
            INK2,
        )
    )
    return svg(
        W,
        y + 42,
        "Worked example of order sensitivity",
        "Two prompts that differ only in the order of the record lines. All three "
        "checkpoints answered F (correct) with Hollyhock first and E (wrong) with it "
        "second.",
        body,
    )


BUILDERS = {
    "architecture.svg": architecture,
    "experimental_design.svg": design,
    "order_sensitivity.svg": effects,
    "accuracy.svg": accuracy,
    "validity.svg": validity,
    "worked_example.svg": worked,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    m = core.load_json(core.METRICS_FILE)
    stale = []
    for name, build in BUILDERS.items():
        out = build(m)
        path = FIG / name
        if args.check:
            if not path.exists() or path.read_text() != out:
                stale.append(name)
        else:
            FIG.mkdir(exist_ok=True)
            path.write_text(out)
            print(f"wrote figures/{name}")
    if stale:
        print(f"stale figures: {stale}; run python3 tools/build_figures.py", file=sys.stderr)
        return 1
    if args.check:
        print(f"{len(BUILDERS)} figures current")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
