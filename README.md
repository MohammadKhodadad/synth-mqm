# synth-mqm

Building a synthetic **MQM** (Multidimensional Quality Metrics) dataset of long-text translation triplets with MQM scores.

> Status: research phase. No dataset or pipeline code yet — see `research/` for findings and open design questions.

## Repo layout

```
synth-mqm/
├─ README.md
└─ research/
   ├─ 01-mqm-research.md              # deep-dive: MQM framework, scoring, LLM judges, long-text issues, synthetic data prior art
   └─ 02-wikipedia-parallel-sources.md # Wikipedia as a source of long truly-translated docs (Content Translation corpus, WikiMatrix, FLORES, …)
```

## What we are aiming for (working definition, to be confirmed)

Long documents + candidate translations (a "triplet", e.g. `source`, `translation_A`, `translation_B`, or `source`, `reference`, `hypothesis`) annotated with MQM error spans and an MQM score, rendered in a format where the score/annotation comes at the end (for judge / reward-model / metric training).

## Key questions to settle before building

See the "Open questions" section at the end of `research/01-mqm-research.md`.
