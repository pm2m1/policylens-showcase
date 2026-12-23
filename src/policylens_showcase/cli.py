"""Command-line demonstration. Offline, standard library only; no model is run.

    python -m policylens_showcase example        # the worked example from the original runs
    python -m policylens_showcase generate --seed 7   # a new synthetic case, live oracle
    python -m policylens_showcase dataset --study b --out DIR   # a full dataset + answers
    python -m policylens_showcase results        # the registered three-model results
    python -m policylens_showcase verify         # recompute every headline number offline

Every block of output carries one of three labels:
  [LIVE]        computed now by the original PolicyLens code (deterministic);
  [RECORDED]    a historical model output from the original runs (not generated here);
  [REGISTERED]  a registered result of release xm1b-v1.0.0.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import textwrap

from policylens import xm1_design as xd
from policylens_showcase import core

DISPLAY = {"qwen3-4b": "Qwen3-4B", "qwen3-8b": "Qwen3-8B", "mistral-7b": "Mistral-7B"}
RULE = "-" * 78


def _box(title: str, text: str) -> str:
    body = "\n".join("  | " + ln for ln in text.split("\n"))
    return f"  {title}\n{body}"


def _diff_marks(a: str, b: str) -> tuple[str, str]:
    la, lb = a.split("\n"), b.split("\n")
    ma = "\n".join(("* " if x != y else "  ") + x for x, y in zip(la, lb, strict=True))
    mb = "\n".join(("* " if x != y else "  ") + y for x, y in zip(la, lb, strict=True))
    return ma, mb


# ---------------------------------------------------------------------------------- example


def cmd_example(_args) -> int:
    w = core.worked_example()
    ex, rows, rescored = w["example"], w["rows"], w["rescored"]
    first, second = rows
    k = first["key"]
    case = k["case"]
    names = (k["presentation"]["x_name"], k["presentation"]["y_name"])
    requested = names[0] if case["requested"] == "X" else names[1]
    print(RULE)
    print("WORKED EXAMPLE: Study A, order comparison", ex["match_id"])
    print("Source: release xm1b-v1.0.0; CUDA float32, batch 32, greedy decoding, A100-80GB")
    print(RULE)
    print("[LIVE] Both prompts regenerated from the frozen name selection by the original")
    print(f"code; dataset digest {w['dataset_digest'][:16]}..., prompt hashes match the")
    print("hashes stored in every prediction record. Lines marked * are the only change.\n")
    a, b = _diff_marks(first["prompt"], second["prompt"])
    print(_box(f"Prompt 1: {requested} (the requested record) listed FIRST", a))
    print()
    print(_box(f"Prompt 2: {requested} listed SECOND (the two record lines swapped)", b))
    print()
    lab = k["labels"]
    other = second["key"]["labels"]
    reports = case["x_reports"] if case["requested"] == "X" else case["y_reports"]
    agree = "agree" if reports[0] == reports[1] else "disagree"
    print("[LIVE] Reference oracle (the task rule applied directly):")
    print(
        f"  requested record {requested}: reports {'/'.join(reports)} -> they {agree}"
        f" -> queue {lab['queue']} -> code {lab['token']}"
    )
    print(
        f"  Prompt 2 has the same answer (queue {other['queue']}, code {other['token']}):"
        " the order of the"
    )
    print("  record lines is not part of the rule. Both records agree here, so even reading")
    print("  the wrong record would give the same answer.\n")
    print("[RECORDED] First-token outputs of the original runs, rescored now [LIVE] by the")
    print("original scoring code (xm1_scoring) from the stored raw records:\n")
    print(f"  {'checkpoint':<12}{'requested first':>18}{'requested second':>19}   outcome rule")
    for model in core.MODELS:
        r1, r2 = (rescored[model][r["id"]] for r in rows)
        rule = "strict_first_token" if model != "mistral-7b" else "variant_first_token"
        note = "headline" if model != "mistral-7b" else "secondary (strict: invalid)"
        f1 = f"{r1[rule]} ({'correct' if r1[rule] == lab['token'] else 'wrong'})"
        f2 = f"{r2[rule]} ({'correct' if r2[rule] == other['token'] else 'wrong'})"
        print(f"  {DISPLAY[model]:<12}{f1:>18}{f2:>19}   {note}")
    print()
    print("[RECORDED] Generated answers (greedy decoding, same prompts), verbatim:\n")
    for model in core.MODELS:
        r1, r2 = (rescored[model][r["id"]] for r in rows)
        print(f"  {DISPLAY[model]:<12} first: {r1['generated_text']!r}")
        print(f"  {'':<12} second: {r2['generated_text']!r}")
        if r1["strict_generated"] is None:
            print(f"  {'':<12} (invalid under both registered parsers: not a bare code)")
    print()
    wrong = {
        rescored[m][second["id"]][r]
        for m, r in (
            ("qwen3-4b", "strict_first_token"),
            ("qwen3-8b", "strict_first_token"),
            ("mistral-7b", "variant_first_token"),
        )
    }
    print("Why it matters: the request, both reports, the policy and the codebook are")
    print("identical; only the display order of the two record lines changed. All three")
    print(
        f"checkpoints answered {lab['token']} (correct) in one order and "
        f"{'/'.join(sorted(wrong))} (wrong) in the other."
    )
    if "disagree" in rescored["mistral-7b"][second["id"]]["generated_text"]:
        print(f"Mistral-7B's generated text also says {requested}'s reports disagree, which the")
        print("prompt contradicts. That is output text, not evidence about internal reasoning.")
    print()
    ch = w["primary_changes"]
    print("Selection (illustrative, post hoc): this comparison was chosen after the results were")
    print("known, because all three checkpoints changed their answer. It is not representative")
    print("and was not randomly sampled.")
    print("[LIVE, from the recorded outcomes] Of the 256 primary Study A comparisons,")
    print(
        f"{ch[3]} changed in all three checkpoints, {ch[2]} in two, {ch[1]} in one and {ch[0]} in none."
    )
    print("Aggregate results over all comparisons: python -m policylens_showcase results")
    return 0


# --------------------------------------------------------------------------------- generate


def make_case(seed: int) -> dict:
    """A new synthetic Study B-style case drawn with `seed` (names from the eligible pool,
    factors uniform). Rendered, twinned and answered by the original xm1_design code."""
    rng = random.Random(seed)
    pool = xd.eligible_names()
    x_name = rng.choice(pool)
    y_name = rng.choice([n for n in pool if n[0] != x_name[0]])
    f = {
        "name_pair": 0,
        "vector": rng.randrange(16),
        "requested": rng.choice("XY"),
        "order": rng.choice(xd.ORDERS),
        "policy": rng.randrange(2),
        "codebook": rng.randrange(2),
        "clause_order": rng.randrange(2),
        "entry_order": rng.randrange(2),
        "wording": rng.randrange(2),
    }
    xr, yr = xd.vector_reports(f["vector"])
    text = xd.render(f, x_name, y_name)
    oracle = xd.oracle(xr, yr, f["requested"], f["policy"], f["codebook"])
    variants = {"original": text}
    for which in ("order", "clause", "entry"):
        variants[which] = xd.presentation_twin(text, which)
    answers = {name: xd.answer_from_text(xd.parse(t)) for name, t in variants.items()}
    if set(answers.values()) != {oracle["token"]}:
        raise core.ShowcaseError(f"oracle disagreement on seed {seed}: {answers}")
    return {
        "seed": seed,
        "factors": f,
        "names": [x_name, y_name],
        "reports": {"X": list(xr), "Y": list(yr)},
        "oracle": oracle,
        "variants": variants,
        "answers_from_text": answers,
    }


def cmd_generate(args) -> int:
    c = make_case(args.seed)
    if args.json:
        print(json.dumps(c, indent=1, sort_keys=True))
        return 0
    f, (xn, yn) = c["factors"], c["names"]
    req = xn if f["requested"] == "X" else yn
    rep = c["reports"][f["requested"]]
    print(RULE)
    print(f"NEW SYNTHETIC CASE, seed {args.seed}  [LIVE: generated now, deterministic]")
    print(RULE)
    print(_box("Prompt as generated", c["variants"]["original"]))
    print()
    labels = {
        "order": "record lines swapped",
        "clause": "policy clauses swapped",
        "entry": "codebook entries swapped",
    }
    for which, label in labels.items():
        _, b = _diff_marks(c["variants"]["original"], c["variants"][which])
        changed = [ln[2:] for ln in b.split("\n") if ln.startswith("* ")]
        print(f"  Twin ({label}); changed line(s):")
        for ln in changed:
            print("    * " + textwrap.shorten(ln, 100))
    o = c["oracle"]
    agree = "agree" if o["requested_agree"] else "disagree"
    print()
    print("[LIVE] Reference oracle: requested record " + req + f" has reports {rep[0]}/{rep[1]}")
    print(f"  -> they {agree} -> queue {o['queue']} -> code {o['token']}")
    print("[LIVE] Answer recovered from each prompt's text alone (parse, then apply rule):")
    for name, ans in c["answers_from_text"].items():
        print(f"  {name:<9} {ans}")
    print("All four presentations have the same correct answer by construction.")
    print("No model was run: no prediction exists for this case and none is simulated.")
    return 0


# ---------------------------------------------------------------------------------- dataset


def cmd_dataset(args) -> int:
    from policylens import position_study as ps

    if args.out.exists():
        raise core.ShowcaseError(f"{args.out} exists; choose a new directory")
    if args.study == "a":
        man = ps.write_dataset(core.SELECTION["A"], args.out)
    else:
        man = xd.write_dataset(core.SELECTION["B"], args.out)
    want = core.load_json(core.METRICS_FILE)["datasets"][f"study_{args.study}"]["dataset_digest"]
    print(f"[LIVE] wrote Study {args.study.upper()} to {args.out}: {man['counts']}")
    same = "equals" if man["dataset_digest"] == want else "DIFFERS FROM"
    print(f"dataset digest {man['dataset_digest'][:16]}... {same} the registered digest")
    keys = [json.loads(x) for x in (args.out / "keys.jsonl").read_text().splitlines()[:4]]
    print("first rows of keys.jsonl (oracle answers; prompts are in prompts.jsonl):")
    for k in keys:
        print(f"  {k['id']}: queue {k['labels']['queue']}, code {k['labels']['token']}")
    return 0 if same == "equals" else 1


# ---------------------------------------------------------------------------------- results


def cmd_results(args) -> int:
    m = core.load_json(core.METRICS_FILE)
    if args.json:
        print(json.dumps(m, indent=1, sort_keys=True))
        return 0
    print(RULE)
    print(
        "[REGISTERED] xm1b results, release "
        + m["release"]
        + " (commit "
        + m["release_commit"][:7]
        + ")"
    )
    print("Historical results of the original runs; nothing here was computed by a model now.")
    print(RULE)
    head = f"  {'measurement':<40}" + "".join(f"{DISPLAY[k]:>13}" for k in core.MODELS)
    print(head)

    def row(label, fn):
        print(f"  {label:<40}" + "".join(f"{fn(m['models'][k], k):>13}" for k in core.MODELS))

    def rep(v, study):
        return v[study]["by_outcome"][v["reported_outcome"]]

    row("Study A order effect (pp)", lambda v, k: f"{rep(v, 'A')['primary_estimate_pp']:+.2f}")
    row(
        "  numerator / comparisons",
        lambda v, k: f"{rep(v, 'A')['primary_numerator']}/{rep(v, 'A')['primary_comparisons']}",
    )
    row("Study B primary effect (pp)", lambda v, k: f"{rep(v, 'B')['primary_estimate_pp']:+.2f}")
    row(
        "  numerator / comparisons",
        lambda v, k: f"{rep(v, 'B')['primary_numerator']}/{rep(v, 'B')['primary_comparisons']}",
    )
    row("Study B accuracy", lambda v, k: f"{100 * rep(v, 'B')['correct'] / 32768:.1f}%")
    row(
        "Study B valid outputs (reported rule)",
        lambda v, k: f"{100 * rep(v, 'B')['valid'] / 32768:.1f}%",
    )
    row(
        "Study B valid outputs (strict rule)",
        lambda v, k: f"{100 * v['B']['by_outcome']['strict_first_token']['valid'] / 32768:.1f}%",
    )
    row(
        "outcome rule reported",
        lambda v, k: "strict" if v["reported_outcome"].startswith("strict") else "variant",
    )
    print()
    print("  Effects are differences, between matched prompts that differ only in which")
    print("  record is listed first, in the share of answers going to a specified queue")
    print("  (Study A: queue B; Study B: the queue of the first-listed policy clause).")
    print("  They are not accuracy gains, and the two studies measure different estimands")
    print("  (docs/methodology.md).")
    print("  Mistral-7B: its strict first token was invalid on every prompt, so it gives no")
    print("  estimate; its values use the registered secondary (spacing-variant) outcome.")
    print("  Accuracy counts invalid outputs as wrong; a constant answer would score 50%.")
    return 0


# ----------------------------------------------------------------------------------- verify


def cmd_verify(args) -> int:
    print(RULE)
    print("[LIVE] Offline verification: regenerate both datasets, recompute every")
    print("registered value from the recorded outcomes with the original analysis code,")
    print("and rescore the worked example's raw records. No model is run.")
    print(RULE)
    checks = core.verify()
    failed = [c for c in checks if not c["ok"]]
    print(RULE)
    print(f"{len(checks) - len(failed)}/{len(checks)} checks passed")
    if args.json_out:
        args.json_out.write_text(json.dumps(checks, indent=1) + "\n")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    from pathlib import Path

    ap = argparse.ArgumentParser(
        prog="python -m policylens_showcase",
        description="Offline PolicyLens demonstration (no model is run).",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("example", help="the worked example from the original runs")
    g = sub.add_parser("generate", help="a new synthetic case with the live reference oracle")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--json", action="store_true")
    d = sub.add_parser("dataset", help="write a full study dataset with oracle answers")
    d.add_argument("--study", choices=("a", "b"), default="b")
    d.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("results", help="the registered three-model results")
    r.add_argument("--json", action="store_true")
    v = sub.add_parser("verify", help="recompute every headline number offline")
    v.add_argument("--json-out", type=Path)
    args = ap.parse_args(argv)
    try:
        return {
            "example": cmd_example,
            "generate": cmd_generate,
            "dataset": cmd_dataset,
            "results": cmd_results,
            "verify": cmd_verify,
        }[args.cmd](args)
    except core.ShowcaseError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
