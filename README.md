# PolicyLens

**Does a language model apply the same rule when only the layout of its input changes?**
PolicyLens gives models a small, fully specified task with exactly one correct answer, then
changes things that should not matter, such as which of two records is listed first, and
measures whether the answer changes. This repository is an offline, runnable presentation of
the project's three-model study (release
[`xm1b-v1.0.0`](https://github.com/pm2m1/policylens/releases/tag/xm1b-v1.0.0)).

> **Research question.** Can a language model apply the same rule consistently when logically
> irrelevant aspects of the input presentation change?

**Why it matters.** Evaluations of AI reliability and safety often assume that a model which
"knows the rule" applies it the same way however a case is laid out. If the order of two
records can flip a model's decision while the rule, the facts and the correct answer stay
fixed, then accuracy on one presentation says little about behaviour on another, and a
benchmark can over- or under-state reliability depending on formatting. Controlled
experiments with a known correct answer make that sensitivity measurable.

| | |
|---|---|
| **Status** | Completed research; public release `xm1b-v1.0.0`. Not peer reviewed. |
| **Author** | Parth Mishra (independent researcher), with substantial AI coding assistance ([disclosure](#authorship-and-ai-assistance)) |
| **Research repository** | <https://github.com/pm2m1/policylens> (protocols, reports, manuscript, full test suite) |
| **This repository** | a curated showcase: original code, verified results, an offline demo, no model needed |
| **Demo in the browser** | <https://pm2m1.github.io/policylens-showcase/demo/> (the static page `demo/index.html`, served by GitHub Pages) |

## Research at a glance

| | |
|---|---:|
| evaluated model checkpoints (of 14 planned) | **3** |
| synthetic prompts across two studies (2,048 + 32,768) | **34,816** |
| archived prediction records | **135,168** |
| production jobs (2 studies × first token and generated answer × 3 checkpoints) | **12** |
| registered analysis files reproduced byte for byte from the archives | **18** |

The checkpoints are `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B` and `mistralai/Mistral-7B-Instruct-v0.3`
at pinned revisions, each run once (CUDA float32, batch 32, greedy decoding, one NVIDIA
A100-SXM4-80GB). Prediction records are **not independent statistical observations**: prompts
share name pairs, report patterns and templates, and the analysis is descriptive.

**Tests.** The research release's public suite gave **678 passed, 75 skipped** at release, and
its byte-for-byte rerun of the 18 registered files needs the data deposit. Those runs belong to
the research repository. **In this showcase** the test suite runs **72 tests** (19 new and
53 copied unchanged from the release), and `verify` runs **24 offline checks**; see
[Verification](#verification).

## A real example

![Worked example](figures/worked_example.svg)

> **Illustrative, post-hoc selection.** This comparison was chosen after the results were
> known, because all three checkpoints changed their answer in it. Only 5 of the 256 primary
> Study A comparisons behave this way. It is not representative and was not randomly sampled;
> the registered aggregate estimates under [Findings](#findings) are the evidence.

This is one Study A comparison from the original runs. The two prompts differ in one thing:
whether Hollyhock's line or Tarragon's line comes first. The request (Hollyhock), both records'
reports, the policy (agreement → queue B) and the codebook (queue B → F) are identical, so the
correct code is **F** for both. Both records agree, so even reading the wrong record gives F.

All three checkpoints answered **F** with Hollyhock first and **E** with Hollyhock second. The
answers are recorded first tokens; the showcase rescores the stored records with the
original scoring code and regenerates both prompts byte for byte (`python -m
policylens_showcase example`). Mistral-7B's values use its registered secondary outcome (its
first token was the letter with a leading space, which the strict rule counts as invalid). Its
generated text for the second prompt, `E (Hollyhock's reports disagree)`, contradicts the
prompt; that is output text, not evidence about internal reasoning.

**Why it is interesting:** nothing in the rule refers to display order, yet the answer moved
with it in three different models. **How typical it is:** not typical. Of the 256 primary
Study A comparisons, 5 changed in all three checkpoints, 102 in two, 82 in one and 67 in none.
Every comparison, including those where nothing changed, can be browsed in the
[demo page](demo/index.html).

## System architecture

![PolicyLens pipeline](figures/architecture.svg)

1. **Synthetic dataset generation.** Seeded, deterministic generators build every prompt from
   frozen name selections. Prompts and answer keys are separate files joined by ID, so no label
   leaks into a prompt.
2. **Reference oracle.** The rule is written as lookup tables and checked against a literal
   truth table. Every prompt is also parsed back from its text, and the answer recovered from
   the text must match.
3. **Controlled interventions.** Matched pairs differ in exactly one presentation line (record
   order, policy-clause order, codebook-entry order) or in the requested record.
4. **Pinned model inference** (original study only). Frozen job files with a fixed science hash:
   model revision and file hashes, verified letter token IDs, precision, batch size, greedy
   decoding.
5. **Outcome parsing and validation.** First-token outcomes over the full vocabulary (strict and
   spacing-variant), generated answers under a strict and a lenient parser; records bound to the
   wrong prompt or configuration are refused.
6. **Matched behavioural analysis.** Registered estimands with exact fractions, name-pair
   effects, positive controls and an exact decomposition identity.
7. **Verified results and visualization.** Registered analysis files; in this showcase,
   recomputed offline and drawn into the figures and demo.

Details: [docs/architecture.md](docs/architecture.md).

## Experimental methodology

![Experimental design](figures/experimental_design.svg)

- **Study A** (2,048 prompts) reuses the prompts of the project's earlier pos1 experiment and
  varies record order. Its estimand: over 256 matched comparisons, the change in the share of
  queue-B answers when the requested record is listed first rather than second.
- **Study B** (32,768 prompts) is a new, fully crossed design that also varies **policy-clause
  order**, **codebook-entry order** and wording. Its estimand: over 8,192 matched comparisons,
  the change toward the queue named in the **first-listed policy clause**. It decomposes exactly
  into two agreement-branch contrasts plus a validity term, which separates a pull toward the
  first clause from a fixed preference for one branch.
- **The two estimands differ** and their sizes are not comparable.
- **Counterfactual comparisons.** Every estimate compares prompts that differ in one
  presentation factor only; everything that determines the correct answer is held fixed.
- **Positive controls.** Swapping the requested record must change the answer when the records'
  statuses differ; the controls count how often models get both prompts right.
- **Scoring.** Strict first token (headline), spacing-variant first token (secondary), and the
  greedy generated answer under a strict and a lenient parser. Outcome types are never pooled;
  invalid outputs stay in every denominator.
- **Numerical validation.** Before production, each cloud session compared batched with
  single-prompt outputs under registered tolerance rules and reproduced a Qwen3-4B anchor job
  byte for byte. One throughput check failed in both cloud sessions and was admitted under a
  rule adopted before those runs; the failure stays in the record.

Details: [docs/methodology.md](docs/methodology.md).

## Findings

| Measurement | Qwen3-4B | Qwen3-8B | Mistral-7B |
|---|---:|---:|---:|
| Study A order effect | +49.22 pp (126/256) | +17.58 pp (45/256) | +46.09 pp (118/256) |
| Study B primary effect | +11.95 pp (979/8,192) | +4.55 pp (373/8,192) | +4.22 pp (346/8,192) |
| Study B accuracy | 36.1% (11,826/32,768) | 63.6% (20,828/32,768) | 62.6% (20,503/32,768) |
| Study B output validity | 61.6% (20,170/32,768) | 100% (32,768/32,768) | 100% (32,768/32,768) |

![Order effects](figures/order_sensitivity.svg)

- **What the effects measure.** Each is the difference, between prompts that differ only in
  which record is listed first, in the share of answers going to a specified queue (Study A:
  queue B; Study B: the first-listed clause's queue). They are **not accuracy improvements**.
- **Record order changed the answers of all three configurations.** In Study A the effect is
  positive in every one of the 8 name pairs for each checkpoint.
- **Mistral-7B uses its registered secondary outcome.** Its strict first token was invalid on
  every prompt (0% validity under the strict rule), so the strict outcome gives no estimate: a
  registered 0 over all-invalid outputs is not evidence of no effect. Its values above use the
  registered spacing-variant outcome, which accepts the letter with a leading space. For both
  Qwen checkpoints the two rules agree on every prompt.
- **A same-signed effect can hide different patterns.** In Study B, Qwen3-8B and Mistral-7B show
  a branch contrast with the same sign whichever clause comes first (read by the protocol as a
  fixed branch preference); Qwen3-4B's contrast reverses sign (read as consistent with a
  position-to-clause association) and carries a nonzero validity term.
- **No configuration came near the ceiling on any positive control.**

![Study B accuracy](figures/accuracy.svg)

Accuracy counts invalid outputs as wrong, and a constant answer would score 50%. Validity
depends on the outcome rule:

![Output validity](figures/validity.svg)

Full results and the decomposition: [docs/findings.md](docs/findings.md).

## Engineering

- **Python, standard library only.** The evaluation package (`src/policylens/`) and the showcase
  layer have no third-party runtime dependency; pytest is the only development dependency.
- **Deterministic generation.** Frozen seeds and name selections; both datasets regenerate byte
  for byte and are addressed by SHA-256 digests.
- **Reference oracle.** Direct lookup rules, tested against a truth table, plus a
  render-and-parse route to the same answer.
- **Original inference** used PyTorch and Hugging Face Transformers in a separate, pinned
  environment (CUDA float32, greedy decoding). They are not needed here.
- **Numerical validation and execution gates.** Registered closeness rules, byte-identical
  anchors, frozen job files with science hashes, and runners that refuse stale or edited jobs.
- **Checksummed artifacts.** Datasets, exports and analysis files carry SHA-256 values; the
  showcase records the hashes of its sources.
- **Automated testing and offline reproducibility.** Every number in this README's results
  table is recomputed offline by `verify` and checked by the tests; figures and the demo are
  rebuilt from verified files and checked for currency.

## Quick start

Requires Python 3.11 or newer. No GPU, model weights or network access are needed after
installing.

```bash
git clone https://github.com/pm2m1/policylens-showcase.git
cd policylens-showcase
python3 -m venv .venv && . .venv/bin/activate
pip install -e . pytest                                  # or: uv sync

python -m policylens_showcase dataset --study b --out build/study_b   # 32,768 prompts + answers
python -m policylens_showcase generate --seed 7          # a new case, its twins and the oracle answer
python -m policylens_showcase example                    # the worked example, rescored offline
python -m policylens_showcase results                    # the registered three-model results
python -m policylens_showcase verify                     # recompute every headline number (24 checks)
python -m pytest -q                                      # the showcase test suite
```

Then open `demo/index.html` in a browser (or the [hosted copy](https://pm2m1.github.io/policylens-showcase/demo/))
to browse all 256 Study A comparisons. Without
installing anything: `PYTHONPATH=src python3 -m policylens_showcase verify`.

Every block of output is labelled **[LIVE]** (computed now by the original code),
**[RECORDED]** (a historical model output from the original runs) or **[REGISTERED]** (a
registered result of the release). The showcase never runs a model and never simulates a
prediction: a newly generated case has an oracle answer but no model output.

## Verification

Run on the candidate commit from a fresh clone:

| check | result |
|---|---|
| `python -m policylens_showcase verify` | 24/24 checks passed: both dataset digests, prompt IDs and counts, 12 recomputed outcome analyses, example selection, 6 rescored raw-record pairs |
| `python -m pytest -q` | 72 passed: 19 showcase tests and 53 original tests (`test_oracle.py`, `test_render.py`) |
| figures and demo | rebuilt from the verified files, byte-identical (`tools/build_figures.py --check`, `tools/build_demo.py --check`) |
| unchanged original files | 21 files match release `xm1b-v1.0.0` by SHA-256 (`tools/original_files.sha256`) |

These are checks of this showcase. They are not the research release's 678-test suite, which
this repository does not run. How the result files were extracted from the release's data
deposit, and what can and cannot be checked before that deposit is published:
[docs/reproducibility.md](docs/reproducibility.md).

### What has and has not been checked

| kind of check | status |
|---|---|
| **Project self-audits** | Done. The analysis code, the recount checks (70 per configuration), the audit scripts, the release's tests and this showcase's `verify` and tests were all written by the same AI assistant that wrote the code they check. They show internal consistency, not correctness. |
| **External archive consistency checks** | Reported by the author. A review of the archives that the author commissioned outside the assistant's work recomputed the 24 primary values and 24 validity counts from the 135,168 archived records. A separate release-candidate check rebuilt the 18 registered analysis files byte for byte. The assistant did not run these checks and records them as the author reported them. They recompute results from the same archives, so they cannot detect a problem in how those outputs were produced. |
| **Independent scientific replication** | None. No one outside the project has rerun the models, regenerated the outputs or re-implemented the analysis. |
| **Peer review** | None. The work has not been submitted to, reviewed by or accepted at any journal or conference. |

## Limitations

- Three of fourteen planned checkpoints ran, each in one primary configuration.
- The task is synthetic; nothing here establishes the reliability of real-world routing or
  decision systems.
- The two studies measure different outcomes; their sizes are not comparable.
- Invalid outputs affect interpretation: Mistral-7B's results rest on its secondary outcome,
  and Qwen3-4B's accuracy differences are partly validity differences.
- No causal effect of model size or family was established, and no internal mechanism was
  identified.
- The protocol freeze was local (a Git commit), not a public preregistration.
- Qwen3-8B's funding was approved after the Qwen3-4B and Mistral-7B results had been opened (its
  settings were registered before it ran).
- The novelty is modest: order sensitivity is well documented, and a first-of-two instruction
  preference in Qwen3 models was reported before.
- The project's checks were written by the same AI assistant as the code. External checks of
  the archives were reported by the author; there has been no independent replication and no
  peer review ([details](#what-has-and-has-not-been-checked)).

Full list: [docs/limitations.md](docs/limitations.md).

## Research provenance

This repository is a curated presentation of **PolicyLens release `xm1b-v1.0.0`**, commit
`4ff33f9d6dfe08988803a44098830c9ff3094391`, at <https://github.com/pm2m1/policylens>. The research
repository holds the frozen protocol and its amendments, the closeout reports with tables
T1–T15, the manuscript source, the literature review, the full test suite and the reproduction
guide.

- `src/policylens/` (13 modules), `data/` and four test files are **unchanged copies** from that
  release, checked by SHA-256.
- `results/` and `examples/` were extracted from the release's **data deposit**, which holds the
  raw prediction archives and registered analysis files. **That deposit has not yet been
  published.** Until it is, this repository carries only what the offline checks need: one
  character per prompt for each first-token outcome rule, and, for the worked example's two
  prompts, the record fields the original scoring code reads (12 reduced records). Other
  execution metadata is left out.
- Everything else (the `policylens_showcase` package, tools, figures, demo and documentation)
  is new and was written for this showcase.

## Authorship and AI assistance

**Author:** Parth Mishra, independent researcher. Parth Mishra initiated and directed the
research project, approved its experimental design and recorded scientific decisions,
coordinated its execution, reviewed its findings, and takes responsibility for its content.

**AI assistance:** an AI coding assistant (Claude, by Anthropic) drafted most of the code,
analyses and text of this work, including the manuscript, its figures and the literature
review, under the author's direction, and built this showcase. It is not an author. The recount
checks and audit scripts were written by the same assistant, so they are not independent of
the code they check. See [docs/ai_assistance.md](docs/ai_assistance.md) and
[what has and has not been checked](#what-has-and-has-not-been-checked).

The work received no external funding.

## Licence and citation

Code: Apache 2.0 ([LICENSE](LICENSE)). Documentation, figures, name selections and aggregate
statistics: CC BY 4.0 ([LICENSES/CC-BY-4.0.txt](LICENSES/CC-BY-4.0.txt)). Recorded model
outputs are included for verification only, and no licence is granted for them. See
[LICENSING.md](LICENSING.md), [NOTICE](NOTICE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). To cite, use
[CITATION.cff](CITATION.cff), which points to the research release.
