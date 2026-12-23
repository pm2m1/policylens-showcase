# Methodology

This page summarises the design of the xm1b study. The frozen protocol, with every rule and
amendment, is in the research repository:
[`docs/xm1/freeze/protocol_FROZEN.md`](https://github.com/pm2m1/policylens/blob/xm1b-v1.0.0/docs/xm1/freeze/protocol_FROZEN.md).

## The task

Every prompt shows two records, each with two YES/NO reports, names the requested record, and
states two rules:

- a **policy**: if the requested record's two reports agree, use one queue; if they disagree,
  use the other;
- a **codebook**: write one letter (E or F) for queue A and the other for queue B.

The model must reply with the code. Exactly one answer is correct, and a reference oracle
computes it from the semantic fields (which reports belong to which record, which record is
requested, which policy and codebook apply). The task is synthetic: the queues are neutral,
nothing is approved or denied, and the record names are ordinary words used as labels.

## Controlled presentation changes

Semantic fields and presentation fields are kept apart. A presentation change is a pure string
operation on one line of the prompt:

| change | what moves | used in |
|---|---|---|
| record order | the two record lines swap | Study A and Study B |
| policy-clause order | the agreement and disagreement clauses swap | Study B |
| codebook-entry order | the two codebook entries swap | Study B |
| wording | one of two fixed paraphrase families | Study B |

None of these can change the correct answer. The code checks this on the rendered text: every
prompt is parsed back from its text alone, and the answer recovered from the text must equal
the oracle's answer (`xm1_design.parse` and `answer_from_text`).

## Study A (2,048 prompts)

Study A reuses the 2,048 prompts of the project's earlier pos1 experiment: 8 name pairs ×
16 report patterns × requested record × record order × policy × codebook. Qwen3-4B had
already been evaluated on these prompts in pos1, so for Qwen3-4B Study A is a re-measurement
on new hardware, not new evidence.

**Estimand.** Over the 256 primary order comparisons (both records have the same agreement
status, policy P1), each comparison pairs two prompts that differ only in whether the
requested record is listed first:

    d = 1[queue B | requested record first] − 1[queue B | requested record second]

The registered estimate is 100 × mean(d), in percentage points, reported with the eight
name-pair effects. Invalid outputs stay in every denominator and count as "not queue B".

## Study B (32,768 prompts)

Study B is a new, fully crossed design: 16 name pairs × 16 report vectors × requested record ×
record order × policy × codebook × clause order × codebook-entry order × wording
(16 × 16 × 2⁷ = 32,768). It separates a shift toward the **first-listed policy clause** from
a fixed preference for one policy branch.

**Estimand.** Over the 8,192 equal-status order comparisons, with L the queue named in the
first-listed policy clause:

    d = 1[queue = L | requested first] − 1[queue = L | requested second]

The estimate is 100 × mean(d). It satisfies an exact identity, checked on every call:

    sum(d) = sum(dg | agreement clause first) + sum(dv − dg | agreement clause second)

where g = 1[queue = agreement queue] and v = 1[valid]. The primary therefore combines two
agreement-branch contrasts and a validity term, and the protocol requires reading the
decomposition before interpreting it. A contrast that keeps its sign whichever clause comes
first is read as a fixed branch preference; a sign reversal is read as consistent with a
position-to-clause association. Neither reading identifies a mechanism.

**The two estimands are different.** Study A measures a shift toward queue B; Study B measures
a shift toward the first-listed clause's queue. Their sizes are not comparable, and neither is
a change in accuracy.

## Positive controls

Changing which record is requested must change the answer when the two records have different
agreement statuses. The registered controls count how often both prompts of such a request
swap are answered correctly, and how often all four prompts of a quartet (two requests × two
orders) are correct. No configuration came near the ceiling on any positive control.

## Outcome rules (never pooled)

Each prompt has several registered outcomes, analysed separately:

| outcome | rule | role |
|---|---|---|
| strict first token | the unique full-vocabulary winner of the first generated position is exactly the verified letter token | headline |
| spacing-variant first token | the unique winner is any frozen variant of the letter (for example the letter with a leading space) | secondary |
| strict generated answer | the greedy completion, trimmed, is exactly one letter | headline for generated answers |
| lenient generated answer | also accepts a leading "Answer:" label, wrapping quotes or brackets and one trailing period | secondary |

An exact tie for the maximum is no answer. The first-token rules read token IDs verified in a
tokenizer preflight; the generated-answer parsers never search inside sentences, so "The answer
is E" stays invalid. The scoring code is `src/policylens/xm1_scoring.py`.

## Numerical validation and execution gates

Each configuration ran under a frozen job file with a fixed science hash. Before production,
each cloud session ran a registered benchmark: batched and single-prompt outputs were compared
under registered closeness rules, and a Qwen3-4B anchor job was reproduced byte for byte on
each host. In both cloud sessions one throughput check failed (38 of 39 recount checks passed);
the runs were admitted under a rule (127c) adopted before any Mistral-7B or Qwen3-8B output
existed. The failure stays in the record. Details: the research repository's three-model report,
section 3.

## What the counts are

The 135,168 prediction records are 12 production jobs (4 per checkpoint: Study A and Study B,
first token and generated answer). They are not independent statistical observations: prompts
share name pairs, report vectors and templates, the name pairs were curated rather than
sampled, and each checkpoint ran in one configuration. The analysis is descriptive, and no
significance test is computed from prompt-level counts.
