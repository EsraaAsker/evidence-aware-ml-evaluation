# Evidence-Aware ML Evaluation

![tests](https://github.com/EsraaAsker/evidence-aware-ml-evaluation/actions/workflows/tests.yml/badge.svg)

A portfolio project for turning a large experiment archive into a traceable, publication-ready
evidence package. Every reported claim maps to an artifact, an exact metric, a protocol, and an
explicit limitation.

## Core idea

Results are separated into four states, and the state travels with the number wherever it is
quoted:

- **Verified** results, directly supported by a retained artifact and protocol.
- **Exploratory** results, real but not yet controlled enough to headline.
- **Inconclusive** interventions, where the paired test does not support the claimed gain.
- **Quarantined** results with leakage or provenance problems, which must not support a final
  claim.

The worked example is a wearable-sensor rehabilitation project: nine activity classes, 4,831
prepared windows from 31 participants, and a sensor-reduction sweep that had to be withdrawn.

## What the package contains

| File | What it holds |
| --- | --- |
| `FINAL_EVIDENCE_REPORT.md` | The decision record: what is defensible, what is withdrawn, and why. |
| `dataset_verified_counts.csv` | Participants, trials, windows and per-class counts per exercise, recomputed from the prepared arrays. |
| `official_label_mapping.csv` | Raw label to exercise, official class, paper alias and binary label. |
| `artifact_status.csv` | One row per claim area with its evidence state and the artifact behind it. |
| `sensor_reduction_search.csv` | The search for a leakage-controlled sensor sweep, which found none. |
| `final_evidence_builder.py` | The script that rebuilds the package from the artifacts. |

Headline numbers from the stored five-fold ensemble reference: 85.58% +/- 3.56% accuracy,
86.06% +/- 3.02% balanced accuracy, 85.85% +/- 3.26% Macro-F1. The symmetry-fusion variant is a
small descriptive gain that the available paired test does not confirm.

The most useful audit result is a negative one: the historical sensor-reduction sweep evaluated
the outer held-out loader every epoch and kept the best state, so its sensor-count and placement
numbers are test-informed and are quarantined rather than reported.

## Why it matters for AI engineering

Production AI systems need more than a trained model. They need evaluation you can defend:
reproducible artifacts, model-risk awareness, and a clear statement of what the evidence does
and does not support.

## Reproducing

```bash
pip install -r requirements.txt
export SQUAT_ROOT=/path/to/squat_experiments   # Windows: set SQUAT_ROOT=...
python final_evidence_builder.py
```

`SQUAT_ROOT` points at the directory holding `deep_data/`, `reference_latest/`, `package/` and
`results/`. The builder copies the source artifacts it can find, recomputes the dataset counts,
and writes the status table; a missing root stops it with a message naming the variable. Raw
sensor data and credentials are not included in the repository.

## Tests

```bash
python -m pytest -q
```

Six tests keep the package honest: the builder parses and reads `SQUAT_ROOT`, the dataset counts
sum to the 4,831 windows the report quotes, the label mapping covers every class exactly once per
exercise, the status table uses only the documented vocabulary, and the sensor-reduction search
still makes no claim. CI runs them on every push.

## Related repositories

- [squat-error-diagnostics](https://github.com/EsraaAsker/squat-error-diagnostics) is one of the
  diagnostic packages folded into this evidence set.
- [time-series-leakage-audit](https://github.com/EsraaAsker/time-series-leakage-audit) is the
  protocol audit that produced the quarantine decision.

## Disclaimer

The underlying project is a research prototype for rehabilitation-exercise analysis, not a
medical diagnostic system.
