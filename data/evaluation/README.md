# Evaluation data required

The proposal metrics are implemented in `src/evaluation/proposal_metrics.py`, but honest
evaluation results require human labels that are not yet present in this repository.

Supply:

- 50–100 public or synthetic deck files;
- one expected structured-field record per deck;
- approximately 30 retrieval questions with relevant page/slide citations;
- human judgements of whether each generated memo claim is supported by its citation.

Do not report extraction accuracy, Recall@5, or citation correctness until this labelled set
has been reviewed and versioned. Never use confidential decks in the public demo.
