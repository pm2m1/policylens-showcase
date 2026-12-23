# Limitations

The registered results are descriptive measurements of three named model configurations on a
synthetic task. The full list (29 items) is
[`docs/xm1/release/limitations.md`](https://github.com/pm2m1/policylens/blob/xm1b-v1.0.0/docs/xm1/release/limitations.md)
in the research repository. The main ones:

1. **3 of 14 planned checkpoints ran.** The protocol registers a panel of 14 checkpoints; three
   ran (Qwen3-4B, Mistral-7B-Instruct-v0.3, Qwen3-8B). Three of 14 is not a sample of the panel.
2. **One configuration per checkpoint.** CUDA float32, batch 32, greedy decoding, one prompt
   format, one GPU type. The results may not hold under sampling, other precisions, prompts,
   answer formats or hardware.
3. **A synthetic task.** Neutral queues and label-like names. Nothing here establishes
   reliability of real-world routing, review or decision systems.
4. **The two studies measure different outcomes.** Study A: a shift toward queue B. Study B: a
   shift toward the first-listed clause's queue, made of two branch contrasts and a validity
   term. Their sizes are not comparable, and neither is an accuracy change.
5. **Invalid outputs affect interpretation.** Mistral-7B's strict first token was invalid on
   every prompt, so its results rest on its registered secondary outcome. Qwen3-4B gave a valid
   first token on only 61.6% of Study B prompts, so its accuracy differences are partly
   validity differences, and its Study B primary carries a nonzero validity term.
6. **No causal model-size or family effect.** One checkpoint per size, different hosts and
   drivers, and different training. Differences between checkpoints are descriptions, not
   effects.
7. **No internal mechanism was identified.** Agreement between first-token and generated
   outcomes says nothing about internal computation, and generated explanations are output
   text, not evidence about reasoning.
8. **Descriptive statistics over curated name pairs.** Prompt-level counts and prediction
   records are not independent observations, and no significance test is computed from them.
9. **The freeze was local, not a public preregistration.** The protocol was frozen at a local
   Git commit on 20 December 2026 (local clock) and amended by dated entries. No third party
   holds a timestamp of the freeze.
10. **Qwen3-8B was funded after earlier results were opened.** Its jobs were registered before
    any Qwen3-8B output existed, and no scientific setting changed, but the choice to run it was
    made with the Qwen3-4B and Mistral-7B results known.
11. **Study A is not new evidence for Qwen3-4B.** Its prompts are those of the earlier pos1
    experiment, on which Qwen3-4B had already been evaluated.
12. **Checks are mostly self-audits.** The analysis code, recount checks, audit scripts and this
    showcase were written by the same AI coding assistant under the author's direction; they
    are consistency checks, not evidence of correctness. The only external checks are the
    author-reported archive consistency checks: an archive review the author commissioned
    outside the assistant's work, which recomputed the 24 primary values and 24 validity counts
    from the 135,168 records, and a release-candidate check that rebuilt the 18 registered
    analysis files. These recompute results from the same archives. No independent scientific
    replication (rerunning the models or re-implementing the analysis) has taken place.
13. **Modest novelty.** Order sensitivity is well documented; the contribution is the controlled
    design and its decomposition, not a new phenomenon. The literature review was screened by
    the AI assistant alone, and most included papers were read from their abstracts.
14. **Not peer reviewed.** The research has not been peer reviewed or accepted for publication.
15. **The raw-output data deposit is not yet published.** This showcase includes compact
    per-prompt outcomes and 12 raw records; the full prediction archives await the deposit.
