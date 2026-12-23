# Findings

All values are registered results of release `xm1b-v1.0.0`, one configuration per checkpoint
(CUDA float32, batch 32, greedy decoding, one NVIDIA A100-SXM4-80GB). Every value below is
recomputed by `python -m policylens_showcase verify` from `results/recorded_outcomes.json`
with the original analysis code. The full report, with tables T1–T15, is
[`docs/xm1/threemodel/threemodel_report.md`](https://github.com/pm2m1/policylens/blob/xm1b-v1.0.0/docs/xm1/threemodel/threemodel_report.md)
in the research repository.

![Order effects](../figures/order_sensitivity.svg)

## Registered primary estimates

| measurement | Qwen3-4B | Qwen3-8B | Mistral-7B |
|---|---:|---:|---:|
| Study A order effect | +49.22 pp (126/256) | +17.58 pp (45/256) | +46.09 pp (118/256) |
| Study B primary effect | +11.95 pp (979/8,192) | +4.55 pp (373/8,192) | +4.22 pp (346/8,192) |
| outcome rule | strict first token | strict first token | spacing variant (secondary) |

**Mistral-7B.** Its strict first token was invalid on every prompt in both studies: its most
likely first token was the letter with a leading space. An all-invalid outcome gives exactly 0
by construction, so the registered strict value (+0.00) is not evidence of no order effect. Its
values rest on the registered secondary (spacing-variant) outcome, which the protocol
anticipated for this checkpoint. For both Qwen checkpoints, the strict and variant outcomes are
identical on every prompt.

**What the effects mean.** Each effect is a difference, between prompts that differ only in
which record line comes first, in the share of answers going to a specified queue. They are
not accuracy gains or losses.

- **Study A.** The requested record being listed first raised queue-B answers in every
  configuration with an informative outcome, and in all 8 name pairs of each.
- **Study B.** The primary is positive in the same configurations, but its decomposition
  differs. For Qwen3-8B and Mistral-7B, the agreement-branch contrast keeps its sign whichever
  clause is listed first, and the validity term is 0: under the protocol this reads as a fixed
  branch preference. For Qwen3-4B the contrast reverses sign (+18.65 with the agreement clause
  first, −3.47 with it second), which the protocol reads as consistent with a position-to-clause
  association; Qwen3-4B also has a nonzero validity term (+1.78).

## Accuracy and validity

![Study B accuracy](../figures/accuracy.svg)

| Study B (32,768 prompts) | Qwen3-4B | Qwen3-8B | Mistral-7B |
|---|---:|---:|---:|
| correct | 11,826 (36.1%) | 20,828 (63.6%) | 20,503 (62.6%) |
| valid, reported rule | 20,170 (61.6%) | 32,768 (100%) | 32,768 (100%) |
| valid, strict rule | 20,170 (61.6%) | 32,768 (100%) | 0 (0%) |

Accuracy counts invalid outputs as wrong; a constant answer would score 50%. Much of
Qwen3-4B's lower accuracy reflects invalid output.

![Output validity](../figures/validity.svg)

## Positive controls

Changing the requested record must change the answer when the two records have different
agreement statuses. No configuration came near the ceiling:

| Study B positive control | Qwen3-4B | Qwen3-8B | Mistral-7B |
|---|---:|---:|---:|
| different-status request swaps, both answers correct | 946/8,192 (11.5%) | 2,933/8,192 (35.8%) | 3,601/8,192 (44.0%) |
| different-status quartets, all four correct | 0/4,096 (0.0%) | 326/4,096 (8.0%) | 1,335/4,096 (32.6%) |

Mistral-7B on its secondary outcome. The counts are in `results/verified_metrics.json` under
`positive_controls` and are recomputed by `verify`.

## What this does not show

- **No effect of model size or family.** One checkpoint per size, one configuration each,
  different hosts and drivers. Qwen3-8B's Study A estimate is smaller than Qwen3-4B's, but
  Mistral-7B, of similar size to Qwen3-8B, has an estimate close to Qwen3-4B's.
- **No mechanism.** Nothing here identifies how a checkpoint produces its answers.
- **No real-world reliability claim.** The task is synthetic, and the results describe these
  three configurations only.
- **Modest novelty.** Order sensitivity is well documented, and a first-of-two instruction
  preference in Qwen3 models was reported before (WhoWins, arXiv:2610.33201). The contribution
  is a fully crossed, locally frozen design with one correct answer, an exact decomposition of
  the order effect, and the observation that a same-signed effect can hide different patterns.

See [limitations.md](limitations.md).
