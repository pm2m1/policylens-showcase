# AI assistance

**The research.** An AI coding assistant (Claude, by Anthropic) drafted most of the code,
analyses and text of PolicyLens, including its manuscript, figures and literature review, under
the author's direction. Parth Mishra initiated and directed the research project, approved its
experimental design and recorded scientific decisions, coordinated its execution, reviewed its
findings, and takes responsibility for its content. The assistant is not an author. Its
contributions are logged session by session in the research project's records.

The recount checks and audit scripts were written by the same assistant, so they are
self-audits: they are not independent of the code they check. The author reported external
archive consistency checks (an archive review commissioned outside the assistant's work, and a
release-candidate check); the assistant did not run them. No independent scientific
replication has taken place, and the work is not peer reviewed. The README's
[check table](../README.md#what-has-and-has-not-been-checked) separates the four.

**This showcase.** The same assistant built this repository on 24 December 2026, at the
author's request and from the author's written brief, without running any model, renting any
hardware or using any paid service. It:

- selected the 13 original modules, 2 name selections and 4 original test files and copied
  them unchanged from release `xm1b-v1.0.0`;
- wrote the new code (`src/policylens_showcase/`, `tools/`, `tests/test_showcase.py`), the
  figures, the demo page and all documentation;
- extracted `results/` and `examples/` from the release's data deposit with
  `tools/extract_from_deposit.py`, and chose the worked example by the rule stated in it (all
  three checkpoints changed their answer);
- ran the checks reported in the README.

The figures were inspected as rendered images by the assistant. The author approved the
publication of this repository on 24 December 2026, subject to final checks the assistant then
made (reducing the example records to the fields the scoring code reads, the wording of the
check table, and the labelling of the worked example). That approval is not a line-by-line
review, and this file does not record one.
