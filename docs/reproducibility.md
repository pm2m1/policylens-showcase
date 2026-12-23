# Reproducibility

There are three levels. This showcase covers the first two offline; the third ran once, in
the original study.

| level | what it checks | where | needs |
|---|---|---|---|
| 1. Code and datasets | both datasets regenerate byte for byte; the oracle, rendering and parsing agree | this showcase and the research repository | Python ≥ 3.11 |
| 2. Registered numbers | every headline value is recomputed from per-prompt outcomes with the original analysis code | this showcase (from compact outcomes); the research repository plus its data deposit (from the raw records) | Python ≥ 3.11 |
| 3. Model execution | the model outputs themselves | the research repository's runbook | one A100-80GB per checkpoint and the weights; not repeated |

## In this showcase

```bash
python3 -m policylens_showcase verify        # 24 checks; see below
python3 -m pytest -q                         # showcase and copied original tests
python3 tools/build_figures.py --check       # figures match the verified files
python3 tools/build_demo.py --check          # demo page matches the verified files
```

(With an editable install; from a plain clone, prefix the commands with `PYTHONPATH=src`.)

`verify` runs 24 checks, with no network access and no model:

1. regenerate Study A and Study B from `data/` with the original code, and compare each
   dataset digest with the registered digest (`56a7eeb0…`, `5763b474…`);
2. check that the prompt IDs equal those of the recorded outcomes, and that there are
   2,048 + 32,768 prompts;
3. for each checkpoint, study and first-token outcome rule (12 combinations), run the original
   `xm1_analysis.study_a` or `study_b` on the recorded outcomes and compare the result field by
   field with `results/verified_metrics.json`;
4. count how many checkpoints changed their answer in each primary Study A comparison
   (selection of the worked example);
5. rescore the worked example's raw prediction records with the original `xm1_scoring` and
   compare the letters with the recorded outcomes (6 checks).

## What the showcase's files are

| file | content | provenance |
|---|---|---|
| `src/policylens/` | 13 original modules | unchanged copies from release `xm1b-v1.0.0` (SHA-256 checked by the tests) |
| `data/name_selection_study_*.json` | frozen name selections | unchanged copies |
| `results/recorded_outcomes.json` | one character per prompt and rule: 104,448 first-token outcomes per rule (3 checkpoints × 34,816 prompts) | copied from the 6 registered first-token analysis files of the data deposit |
| `results/verified_metrics.json` | registered values | copied from the same files, with their SHA-256 |
| `examples/worked_example.json` | 12 prediction records (2 prompts × 3 checkpoints × first token and generated answer), reduced to the fields the original scoring code reads; other execution metadata omitted | values copied unchanged from the 3 results archives, whose SHA-256 values are recorded |

`tools/extract_from_deposit.py DEPOSIT_DIR` rebuilds the last three files from the data
deposit. The deposit has **not yet been published**; until it is, the extraction cannot be
rerun by a third party, and the outcome strings can be checked only for internal consistency
(they reproduce every registered value) and against the raw records of the worked example.

## In the research repository

The research repository's
[`reproducibility_guide.md`](https://github.com/pm2m1/policylens/blob/xm1b-v1.0.0/docs/xm1/release/reproducibility_guide.md)
gives the full tiers. At release, its public test suite gave 678 passed and 75 skipped tests,
and with the data deposit all 18 registered analysis files were rerun byte for byte. Those
results belong to the research release; this showcase does not run that suite (see the test
counts in the README).

## What is not reproducible offline

Rerunning the models needs the weights at the registered revisions, the pinned environment and
an A100 GPU. Byte-identical outputs were shown only for the Qwen3-4B anchor across two hosts.
On other hardware or software the registered gates decide whether a rerun is acceptable.
