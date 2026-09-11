# Evidence-Aware ML Evaluation

A portfolio project for turning a large experiment archive into a traceable, publication-ready evidence package.

## Core idea

Every reported claim should map to an artifact, an exact metric, a protocol, and an explicit limitation. This project separates:

- Verified results.
- Exploratory results.
- Inconclusive interventions.
- Quarantined results with leakage or provenance problems.

## Included evidence

- Verified dataset counts and official label mapping.
- Baseline and intervention evidence status.
- Error-1/Error-2 diagnostic summaries.
- Validation terminology and protocol decisions.
- Claim-to-evidence reporting structure.

## Why it matters for AI engineering

Production AI systems need more than a trained model. They need reliable evaluation, reproducible artifacts, model-risk awareness, and clear communication of what the evidence does and does not support.

## Reproducibility

The repository contains summary artifacts only. Raw sensor data and credentials are not included.

## Status vocabulary

`verified` means directly supported by a retained artifact and protocol. `inconclusive` means the signal is descriptive but does not meet the project decision rule. `quarantined` means the result must not support a final claim.

## Disclaimer

The underlying project is a research prototype for rehabilitation-exercise analysis, not a medical diagnostic system.
