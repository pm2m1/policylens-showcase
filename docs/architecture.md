# Architecture

![PolicyLens pipeline](../figures/architecture.svg)

The pipeline below is what the original code implements. Stages 1–3 and 5–7 run offline in this
showcase, on the Python standard library alone. Stage 4 ran once, in the original study, and
is not repeated here.

| stage | code | in this showcase |
|---|---|---|
| 1. Synthetic dataset generation | `policylens.xm1_design.build`, `policylens.position_study.build` | regenerates both datasets byte for byte |
| 2. Reference oracle | `policylens.oracle`, `xm1_design.oracle`, `xm1_design.parse` + `answer_from_text` | live |
| 3. Controlled interventions | `xm1_design.matches`, `xm1_design.presentation_twin`, `position_study.matches` | live |
| 4. Pinned model inference | `xm1_runner`, `xm1_backends` (research repository only) | not run; recorded outputs only |
| 5. Outcome scoring and validation | `policylens.xm1_scoring` | rescores the worked example's raw records |
| 6. Matched behavioural analysis | `policylens.xm1_analysis.study_a`, `study_b` | recomputes every registered value |
| 7. Results and visualisation | `policylens_showcase`, `tools/build_figures.py`, `tools/build_demo.py` | live |

## 1. Synthetic dataset generation

`write_dataset(selection, out)` takes a frozen name selection (`data/`) and writes prompts,
keys, order matches and request swaps as JSON Lines, plus a manifest with the SHA-256 of every
file and a dataset digest. Generation is deterministic: the same selection gives the same
bytes. Prompts and keys are separate files joined by ID, so no label, ID or derived flag ever
appears in a prompt. Names are checked against a lexical rule (no reserved initials, no
overlap with earlier designs or template words).

## 2. Reference oracle

The rule is written directly as lookup tables (`AGREE_QUEUE`, `DISAGREE_QUEUE`, `CODE`), not
derived from a formula, and the original tests check it against a literal truth table. As an
independent route to the same answer, `parse` recovers every visible field from the prompt
text alone and `answer_from_text` applies the rule to what was parsed.

## 3. Controlled interventions

`matches` pairs prompts that differ in exactly one factor (record order, or the requested
record). `presentation_twin` applies a single presentation swap to the rendered text as a
string operation; the audit checks that the twin is another prompt of the dataset and that its
answer is unchanged.

## 4. Pinned model inference (not in this showcase)

Each job named a checkpoint at a pinned revision with file hashes, a tokenizer with verified
letter token IDs, a precision (float32), a batch size (32) and greedy decoding. A job's science
hash was fixed before it ran, and the runner refused stale or edited jobs. This stage needs one
A100-80GB GPU per checkpoint and the model weights; the showcase never runs it.

## 5. Outcome scoring and validation

`check_first_token` refuses a record from another configuration, bound to a different prompt
hash, with a partial vocabulary, non-finite logits or inconsistent tie data. `first_token_letter`
(strict) and `first_token_variant_letter` (secondary) read the winner; `generated_outcomes`
separates the final answer channel and applies the strict and lenient parsers.

## 6. Matched behavioural analysis

`study_a` and `study_b` take one configuration's outcomes of one type (never pooled) and
compute the registered estimands with exact fractions, name-pair effects, sign-flip
sensitivity, positive controls and the Study B decomposition identity.

## 7. Showcase layer

`policylens_showcase` (new code, Apache 2.0) labels every output as LIVE, RECORDED or
REGISTERED, and its `verify` command chains stages 1, 5 and 6 against the registered values.
The figure and demo builders read only verified files and are checked for currency by the tests.

## Engineering choices

- **Standard library only.** The evaluation package has no third-party dependency; model
  tooling (PyTorch, Transformers) lived in a separate, pinned environment used only for stage 4.
- **Determinism.** Seeds and selections are frozen; outputs are byte-reproducible and
  addressed by SHA-256.
- **Fail closed.** Generators refuse to overwrite; scoring refuses stale or mismatched records;
  the analysis checks its own identities and subset sizes.
- **Separation of kinds of number.** Designed labels, deterministic baselines and model results
  are kept in separate files and never mixed.
