"""Summaries of the registered xm1b analysis output.

Both the provenance tool (`tools/extract_from_deposit.py`, which copies registered values out
of the release's registered analysis files) and `verify` (which recomputes them with the
original analysis code) use these functions, so the two sides compare like with like. They
select fields; they compute nothing new.
"""

from __future__ import annotations


def _pick(d: dict, *keys: str) -> dict:
    return {k: d[k] for k in keys}


def study_a_summary(r: dict) -> dict:
    """Fields of `policylens.xm1_analysis.study_a` output shown by the showcase."""
    p = r["primary"]
    return {
        "primary_estimate_pp": p["estimate_pp"],
        "primary_numerator": p["decomposition_numerator"],
        "primary_comparisons": p["comparisons"],
        "genuine_AB_flips": p["genuine_AB_flips"],
        "name_pair_effects_pp": {k: v["effect_pp"] for k, v in sorted(p["pairs"].items())},
        "prompts": r["overall"]["prompts"],
        "states": r["overall"]["states"],
        "correct": r["overall"]["strict_correct"],
        "valid": r["overall"]["prompts"] - r["overall"]["states"].get("invalid", 0),
    }


def study_b_summary(r: dict) -> dict:
    """Fields of `policylens.xm1_analysis.study_b` output shown by the showcase."""
    p, c = r["primary"], r["controls"]
    d = p["decomposition"]
    cols = ("numerator", "comparisons", "pair_weighted_pp")
    return {
        "primary_estimate_pp": p["estimate_pp"],
        "primary_numerator": p["numerator"],
        "primary_comparisons": p["comparisons"],
        "name_pair_effects_pp": {k: v["effect_pp"] for k, v in sorted(p["pairs"].items())},
        "decomposition": {
            "agreement_contrast_agreement_clause_first": _pick(
                d["agreement_branch_contrast_agreement_first"], *cols
            ),
            "agreement_contrast_agreement_clause_second": _pick(
                d["agreement_branch_contrast_agreement_second"], *cols
            ),
            "validity_change_agreement_clause_second": _pick(
                d["validity_change_agreement_second"], *cols
            ),
            "identity_holds": d["identity_holds"],
        },
        "prompts": r["overall"]["prompts"],
        "states": r["overall"]["states"],
        "valid": r["overall"]["valid"],
        "correct": r["overall"]["strict_correct"],
        "positive_controls": {
            "different_status_request_swaps_both_correct": _pick(
                c["different_status_request_swaps_must_flip"]["all"], "both_correct", "n"
            ),
            "different_status_quartets_all_four_correct": _pick(
                c["quartets_different_status"], "all_four_correct", "quartets"
            ),
            "equal_status_quartets_all_four_correct": _pick(
                c["quartets_equal_status"], "all_four_correct", "quartets"
            ),
        },
    }
