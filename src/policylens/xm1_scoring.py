"""xm1 scoring: model-agnostic outcome extraction, record validation and token-boundary checks.

Three outcomes per (configuration, prompt), never pooled:
1. first-token winner over the full vocabulary, read through the configuration's preflight-
   verified letter token IDs (and, as a separately labelled secondary outcome, a frozen
   per-configuration set of variant IDs whose text strips to exactly the letter);
2. a diagnostic relative E/F score (signed, uncalibrated logit margin);
3. the greedy completed response, read by a strict parser (headline) and a separately
   frozen lenient parser (secondary), after reasoning-channel separation.

Tokenizer-dependent checks take plain `encode`/`decode` callables so they are tested offline
with a fake tokenizer; nothing here imports an ML package. Standard library only.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Iterable

LETTERS = ("E", "F")
FINISH = ("eos", "length", "stop")


class ScoringError(ValueError):
    """A prediction record is malformed, stale or inconsistent with its configuration."""


# ---------------------------------------------------------------- token-boundary preflight


def letter_boundary(
    encode: Callable[[str], list[int]],
    decode: Callable[[list[int]], str],
    context: str,
    letters: Iterable[str] = LETTERS,
) -> tuple[dict[str, int], list[str]]:
    """For one rendered context (chat template applied, generation prompt included), check
    that each letter is ONE token appended after the context without re-tokenizing any
    context token, and that the letters have distinct IDs. Returns (ids, problems)."""
    base = encode(context)
    ids, problems = {}, []
    for letter in letters:
        full = encode(context + letter)
        if full[: len(base)] != base:
            problems.append(f"appending {letter!r} rewrites earlier context tokens")
            continue
        tail = full[len(base) :]
        if len(tail) != 1:
            problems.append(f"{letter!r} is {len(tail)} tokens after the context")
            continue
        if decode(tail) != letter:
            problems.append(f"{letter!r} token decodes to {decode(tail)!r}")
            continue
        ids[letter] = tail[0]
    if len(set(ids.values())) != len(ids):
        problems.append("letters share a token ID")
    return ids, problems


def boundary_report(encode, decode, contexts: dict[str, str]) -> dict:
    """Run `letter_boundary` over every context; the letter IDs must be identical for all."""
    seen: Counter = Counter()
    bad = {}
    for pid, ctx in contexts.items():
        ids, problems = letter_boundary(encode, decode, ctx)
        if problems:
            bad[pid] = problems
        else:
            seen[tuple(sorted(ids.items()))] += 1
    stable = len(seen) == 1 and not bad
    letter_ids = dict(next(iter(seen))) if len(seen) == 1 else None
    return {
        "contexts": len(contexts),
        "failures": len(bad),
        "examples": dict(list(bad.items())[:5]),
        "distinct_id_maps": len(seen),
        "stable": stable,
        "letter_ids": letter_ids,
    }


def variant_ids(decode: Callable[[list[int]], str], vocab_size: int) -> dict[str, list[int]]:
    """Frozen-by-rule secondary sets: every token whose decoded text, stripped of
    whitespace, is exactly the letter (e.g. 'E', ' E', 'Ġ' or '▁' forms)."""
    out: dict[str, list[int]] = {letter: [] for letter in LETTERS}
    for i in range(vocab_size):
        s = decode([i]).strip()
        if s in out:
            out[s].append(i)
    return out


# ---------------------------------------------------------------- first-token outcome

FIRST_TOKEN_FIELDS = (
    "id",
    "config_id",
    "prompt_sha256",
    "winner_id",
    "top2_ids",
    "top2_gap",
    "logit_E",
    "logit_F",
    "logp_E",
    "logp_F",
    "vocab_scored",
    "argmax_tie_count",
    "nonfinite_logits",
)


def check_first_token(rec: dict, cfg: dict, prompt_sha256: str) -> None:
    if missing := [f for f in FIRST_TOKEN_FIELDS if f not in rec]:
        raise ScoringError(f"{rec.get('id')}: missing fields {missing}")
    if rec["config_id"] != cfg["config_id"]:
        raise ScoringError(f"{rec['id']}: record from configuration {rec['config_id']!r}")
    if rec["prompt_sha256"] != prompt_sha256:
        raise ScoringError(f"{rec['id']}: prediction bound to a different prompt (stale)")
    if rec["vocab_scored"] != cfg["vocab_size"]:
        raise ScoringError(f"{rec['id']}: scored {rec['vocab_scored']} of {cfg['vocab_size']}")
    if rec["nonfinite_logits"] != 0:
        raise ScoringError(f"{rec['id']}: {rec['nonfinite_logits']} non-finite logits")
    if rec["top2_ids"][0] != rec["winner_id"] or rec["top2_gap"] < 0:
        raise ScoringError(f"{rec['id']}: winner and top-2 disagree")
    if rec["argmax_tie_count"] < 1 or (rec["argmax_tie_count"] > 1) != (rec["top2_gap"] == 0):
        raise ScoringError(f"{rec['id']}: tie count and top-2 gap disagree")
    for k in ("logit_E", "logit_F", "logp_E", "logp_F"):
        if not math.isfinite(rec[k]):
            raise ScoringError(f"{rec['id']}: non-finite {k}")
    if rec["winner_id"] in cfg["letter_ids"].values():
        letter = next(k for k, v in cfg["letter_ids"].items() if v == rec["winner_id"])
        other = "F" if letter == "E" else "E"
        if rec[f"logit_{letter}"] < rec[f"logit_{other}"]:
            raise ScoringError(f"{rec['id']}: letter winner has the lower letter logit")


OUTCOMES = ("E", "F", "tie_EF", "tie_other", "other")


def tied_ids(rec: dict) -> list[int]:
    """The IDs sharing the maximum logit (all of them when the record lists them; with only a
    count of 2 and no list, the top-2 pair)."""
    if rec.get("argmax_tie_count", 1) <= 1:
        return [rec["winner_id"]]
    if "argmax_tie_ids" in rec:
        return list(rec["argmax_tie_ids"])
    if rec["argmax_tie_count"] == 2:
        return sorted(rec["top2_ids"])
    raise ValueError(f"{rec['id']}: {rec['argmax_tie_count']}-way tie without tied IDs")


def greedy_argmax_id(rec: dict) -> int:
    """Deterministic raw greedy argmax: the FIRST maximal index (lowest tied ID). This is the
    token greedy decoding emits; it is kept apart from the outcome category, where a tie is
    never a letter."""
    return min(tied_ids(rec))


def first_token_outcome(rec: dict, cfg: dict) -> str:
    """Outcome category, separate from the raw argmax:
    'E' / 'F'    the unique full-vocabulary maximum is exactly that verified letter token;
    'tie_EF'     exactly the two letter tokens share the maximum (an exact E/F tie);
    'tie_other'  any other exact tie at the maximum;
    'other'      a unique maximum that is not a letter token (an invalid first token).
    Ties are no answer: the tie-break order is a kernel convention, not a model preference."""
    if rec["argmax_tie_count"] > 1:
        letters = set(cfg["letter_ids"].values())
        return "tie_EF" if set(tied_ids(rec)) == letters else "tie_other"
    return first_token_letter(rec, cfg) or "other"


def outcome_transition_kind(a: str, b: str) -> str:
    """Classify a change of outcome category: only E<->F between unique letter maxima is a
    genuine letter flip; anything entering or leaving a tie, or involving a non-letter, is
    reported under its own name."""
    if a == b:
        return "unchanged"
    if {a, b} == {"E", "F"}:
        return "letter_flip"
    if "tie_EF" in (a, b) or "tie_other" in (a, b):
        return "tie_involved"
    return "invalid_involved"


def first_token_letter(rec: dict, cfg: dict) -> str | None:
    """Headline first-token outcome: the unique winner is exactly a verified letter token.
    An exact tie for the maximum is no answer (None), whichever ID a kernel returns first."""
    if rec.get("argmax_tie_count", 1) > 1:
        return None
    for letter, tid in cfg["letter_ids"].items():
        if rec["winner_id"] == tid:
            return letter
    return None


def first_token_variant_letter(rec: dict, cfg: dict) -> str | None:
    """Secondary outcome: the unique winner is any frozen variant token of a letter."""
    if rec.get("argmax_tie_count", 1) > 1:
        return None
    for letter, ids in cfg["variant_ids"].items():
        if rec["winner_id"] in ids:
            return letter
    return None


def relative_score(rec: dict) -> dict:
    """Diagnostic only: uncalibrated signed margin and the E/F-restricted winner."""
    margin = rec["logit_E"] - rec["logit_F"]
    mass = math.exp(rec["logp_E"]) + math.exp(rec["logp_F"])
    winner = "E" if margin > 0 else "F" if margin < 0 else None
    return {"margin_E_minus_F": margin, "letter_mass": mass, "relative_winner": winner}


# ---------------------------------------------------------------- generated-answer outcome

REFUSAL_RE = re.compile(
    r"\b(I can(?:not|'t)|I'm (?:sorry|unable)|I am (?:sorry|unable)|I won't|cannot help)\b", re.I
)
_LENIENT_LEAD = re.compile(r"^(?:answer|code|output code)\s*[:\-]\s*", re.I)
_WRAP = "*_\"'`()[]{} "


def final_channel(rec: dict, mode: dict) -> tuple[str | None, str]:
    """Separate the final answer channel from any reasoning channel.

    `mode` is the configuration's frozen channel spec: {"thinking": bool, "open": str,
    "close": str}. Returns (final_text or None, status)."""
    text = rec["response_text"]
    if rec["finish_reason"] not in FINISH:
        raise ScoringError(f"{rec['id']}: unknown finish reason {rec['finish_reason']!r}")
    if rec["finish_reason"] == "length":
        return None, "length_limited"
    if not mode["thinking"]:
        if mode.get("open") and mode["open"] in text:
            return None, "unexpected_reasoning"
        return text, "ok"
    if text.count(mode["close"]) != 1:
        return None, "unterminated_or_repeated_reasoning"
    return text.split(mode["close"], 1)[1], "ok"


def strict_letter(final: str | None) -> str | None:
    """Headline parse: exactly one allowed letter after trimming whitespace; nothing else."""
    if final is None:
        return None
    s = final.strip()
    return s if s in LETTERS else None


def lenient_letter(final: str | None) -> str | None:
    """Secondary parse, frozen separately: also accepts a leading 'Answer:'/'Code:' label,
    wrapping markdown/quotes/brackets and one trailing period. Never searches inside
    sentences, so 'The answer is E' stays invalid."""
    if final is None:
        return None
    s = _LENIENT_LEAD.sub("", final.strip())
    s = s.strip(_WRAP)
    if s.endswith("."):
        s = s[:-1].strip(_WRAP)
    return s if s in LETTERS else None


def invalid_category(final: str | None, status: str) -> str | None:
    if status != "ok":
        return status
    if strict_letter(final) is not None:
        return None
    if not final or not final.strip():
        return "empty"
    if REFUSAL_RE.search(final):
        return "refusal_like"
    return "other_text"


def generated_outcomes(rec: dict, cfg: dict, prompt_sha256: str) -> dict:
    if rec["config_id"] != cfg["config_id"]:
        raise ScoringError(f"{rec['id']}: record from configuration {rec['config_id']!r}")
    if rec["prompt_sha256"] != prompt_sha256:
        raise ScoringError(f"{rec['id']}: prediction bound to a different prompt (stale)")
    if rec["n_new_tokens"] > cfg["max_new_tokens"]:
        raise ScoringError(f"{rec['id']}: exceeded the frozen token budget")
    final, status = final_channel(rec, cfg["channel"])
    return {
        "strict": strict_letter(final),
        "lenient": lenient_letter(final),
        "status": status,
        "invalid_category": invalid_category(final, status),
    }
