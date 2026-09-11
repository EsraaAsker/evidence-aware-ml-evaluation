# Final Evidence Package for the KneE-PAD Paper

## Executive decision

This package consolidates the existing artifacts without model hunting or new experiments. The most important audit result is that the current sensor-reduction sweep is **not final evidence**. Its training script evaluated the outer held-out loader at every epoch and retained the epoch with the best held-out balanced accuracy. This makes the sensor-count and placement numbers test-informed and they are quarantined from the paper's final claims.

The strongest defensible binary reference is the stored five-fold baseline-B ensemble artifact: **85.58% ± 3.56% accuracy, 86.06% ± 3.02% balanced accuracy, and 85.85% ± 3.26% Macro-F1**. The stored ensemble uses five seeds per fold and averages softmax probabilities before trial-level collapse. The accompanying symmetry fusion is a small descriptive improvement, but the available paired test does not support adopting it as a confirmed improvement.

The Error-1 conclusion is supported diagnostically: Error-1 is considerably harder than Error-2 in the available Squat artifact. This supports a representation/model limitation and an exercise- and subject-dependent difficulty claim. It does not prove intrinsic unobservability or a causal mechanism.

## 1. Dataset and label audit

The current prepared representation contains **4,831 windows**. The historical raw memmap declaration in the recovered training code and `package/deep_data/manifest.json` uses shape 4,833. The artifacts establish a two-window discrepancy, but they do **not** preserve a complete row-level audit identifying the exact two omitted recordings. Therefore the paper should report the discrepancy transparently as “4,833 in the historical raw manifest versus 4,831 in the final prepared arrays,” without asserting an unverified biological or recording-level cause. The present counts below are computed directly from `deep_data/labels.npy`, `trial_ids.npy`, and `subjects.npy` and therefore sum to 4,831.

| Exercise | Participants | Trials | Windows | Correct | Error-1 | Error-2 |
|---|---:|---:|---:|---:|---:|---:|
| Squat | 31 | 1,075 | 1,747 | 840 | 475 | 432 |
| Extension | 29 | 914 | 1,202 | 404 | 318 | 480 |
| Gait | 28 | 95 | 1,882 | 485 | 702 | 695 |
| **Total** | **31** | **2,084** | **4,831** | **1,729** | **1,495** | **1,607** |

The official class names and binary mapping are:

| Raw ID | Official class | Exercise | Paper diagnostic alias | Binary target |
|---:|---|---|---|---|
| 0 | Squat | Squat | Correct | Correct |
| 1 | Squat_WT | Squat | Error-1 | Wrong |
| 2 | Squat_FL | Squat | Error-2 | Wrong |
| 3 | Extension | Extension | Correct | Correct |
| 4 | Extension_NF | Extension | Error-1 | Wrong |
| 5 | Extension_LL | Extension | Error-2 | Wrong |
| 6 | Gait | Gait | Correct | Correct |
| 7 | Gait_NF | Gait | Error-1 | Wrong |
| 8 | Gait_HA | Gait | Error-2 | Wrong |

`WT` denotes weight transfer to the healthy leg; `FL` denotes placing the injured leg in front. `NF` denotes not full knee extension. `LL` denotes lifting the limb from the chair. `HA` denotes hip abduction. For every exercise, the binary mapping is **Correct → Correct** and both error subtypes **→ Wrong**. Official label names are supported by the KneE-PAD class table [1].

The exact machine-readable sources are `dataset_counts_verified.csv` and `official_label_mapping.csv`.

## 2. Validation and terminology

The final retained experiments use trial-level splitting before overlapping windows are expanded. Thus, windows from one raw trial do not cross from training to test. Normalization statistics and class weights are estimated from training data only. The recovered ensemble comparison uses the same five outer folds for paired comparisons and selects collapse behavior using inner-CV where documented.

The following distinctions must remain explicit in the manuscript:

| Item | Final status |
|---|---|
| Trial-level split | Supported by the stored manifests and reports |
| Window leakage control | Supported for the retained baseline and diagnostic artifacts |
| Train-only normalization | Supported for retained training scripts and reports |
| Train-only class weights | Supported for retained training scripts and reports |
| Train-only model selection | Supported for the recovered ensemble comparison; **not supported for the sensor sweep** |
| Same folds for paired comparisons | Supported for representation and ensemble-vs-fusion comparisons |
| Subject-held-out or GroupKFold | Not used and must not be described as used |
| `pre-registered` | Do not use unless an actual time-stamped registration exists |
| Recommended terminology | **pre-specified protocol** or **predefined protocol** |

## 3. Main baseline and exercise heterogeneity

The stored implementation specification is a dual-branch model. The EMG branch applies two convolutional blocks, `8→32` and `32→64`. The IMU branch applies two blocks, `48→48` and `48→64`. Each block uses Conv1D, BatchNorm, GELU, a second Conv1D, BatchNorm, GELU, and MaxPool1D. The two branches are temporally aligned, concatenated, and projected to 128 dimensions. The sequence then passes through a two-layer Transformer encoder with eight heads, model dimension 128, feed-forward dimension 256, GELU activation, dropout 0.15, and pre-normalization. Attention pooling uses LayerNorm followed by a scalar attention score and temporal softmax. The head is LayerNorm, dropout 0.25, and a linear classifier. Training uses AdamW with learning rate 2e-4, weight decay 2e-4, cosine annealing, gradient clipping at 1.0, light Gaussian training augmentation, and class-weighted CrossEntropyLoss with label smoothing 0.04.

The recovered baseline-B ensemble reference reports the following aggregate results:

| Metric | Mean ± SD | Source |
|---|---:|---|
| Accuracy | **85.58% ± 3.56%** | `reference_latest/baseline_B_ensemble_summary.csv` |
| Balanced Accuracy | **86.06% ± 3.02%** | same |
| Macro-F1 | **85.85% ± 3.26%** | same |

Its raw Squat class recalls are Correct **84.72%**, Error-1 **73.84%**, and Error-2 **99.62%**, from `recall_comparison.csv`. The ensemble uses **five models/seeds per outer fold**, averages their softmax probabilities, then performs trial-level aggregation. The stored fold-level accuracy values are 80.00%, 88.37%, 84.19%, 86.98%, and 88.37%.

A separate exact binary-collapse artifact reports fold-level binary metrics, but it is not interchangeable with the five-seed ensemble reference. Its fold values are:

| Fold | Accuracy | BA | Macro-F1 | Correct recall | Wrong recall |
|---:|---:|---:|---:|---:|---:|
| 0 | 77.21% | 77.09% | 77.01% | 68.87% | 85.32% |
| 1 | 70.23% | 69.89% | 68.15% | 45.28% | 94.50% |
| 2 | 79.53% | 79.47% | 79.46% | 74.53% | 84.40% |
| 3 | 74.88% | 74.70% | 74.35% | 61.32% | 88.07% |
| 4 | 81.40% | 81.43% | 81.39% | 83.96% | 78.90% |

The aggregate confusion matrix for this exact binary-collapse artifact is:

|  | Predicted Correct | Predicted Wrong |
|---|---:|---:|
| True Correct | 354 | 176 |
| True Wrong | 75 | 470 |

A complete per-exercise fold-level baseline matrix with Correct/Wrong recall, Error-1/Error-2 recall, and confusion matrices was **not found** in the recovered artifacts. The paper should not claim that this missing matrix was extracted.

## 4. Exercise identification and nine-class classification

The retained Level 1 and Level 3 experiments use the same five trial-level folds and baseline architecture, changing only the classifier head.

### Level 1: three-class exercise identification

Classes are Squat, Extension, and Gait. The fold metrics are:

| Fold | Accuracy | BA | Macro-F1 |
|---:|---:|---:|---:|
| 0 | 100.00% | 100.00% | 100.00% |
| 1 | 100.00% | 100.00% | 100.00% |
| 2 | 100.00% | 100.00% | 100.00% |
| 3 | 99.794% | 99.816% | 99.816% |
| 4 | 99.894% | 99.904% | 99.883% |
| **Mean ± SD** | **99.938% ± 0.092%** | **99.944% ± 0.083%** | **99.940% ± 0.086%** |

No confusion matrix artifact was stored for Level 1.

### Level 3: nine-class joint exercise and quality classification

| Fold | Accuracy | BA | Macro-F1 |
|---:|---:|---:|---:|
| 0 | 61.867% | 70.358% | 70.766% |
| 1 | 68.560% | 74.265% | 74.608% |
| 2 | 75.777% | 79.675% | 79.068% |
| 3 | 71.200% | 75.429% | 75.854% |
| 4 | 78.564% | 81.771% | 81.871% |
| **Mean ± SD** | **71.193% ± 6.505%** | **76.300% ± 4.515%** | **76.433% ± 4.251%** |

No confusion matrix artifact was stored for Level 3. The exact source is `results/levels/level3_fold_metrics.csv`.

## 5. Persistent difficult error: Error-1 versus Error-2

The strongest supported difficult-error claim concerns Squat. In the recovered three-class baseline artifact, Correct-versus-Error-1 accuracy was **72.94% ± 3.73%**, compared with **96.09% ± 3.55%** for Correct-versus-Error-2. Three-class recall was Error-1 **65.88% ± 9.54%** and Error-2 **98.85% ± 1.70%**.

The recovered ensemble's raw Squat recalls were Correct **84.72%**, Error-1 **73.84%**, and Error-2 **99.62%**. Its trial-level binary confusion matrix was:

|  | Predicted Correct | Predicted Wrong |
|---|---:|---:|
| True Correct | 447 | 83 |
| True Wrong | 69 | 476 |

All 69 Wrong→Correct errors in that recovered artifact were Error-1; no Error-2 trial was missed in that direction. This is evidence that the remaining binary failure is concentrated in the subtle Error-1 family.

The temporal diagnostic divided observed windows within a trial into early, middle, and late thirds by order. It did not claim descent, bottom, or ascent because no validated physiological phase detector was available. Error-1 recall was 86.54% early, 75.66% middle, and 85.58% late. Error-2 recall was 100% in all thirds. This supports a temporal-localization hypothesis but is not a causal test.

The participant diagnostic found an unweighted subject-level Error-1 recall mean of **59.81%**, SD **37.67 percentage points**, minimum 0%, and maximum 100% among subjects with Error-1 trials. This is diagnostic only because subject trial counts differ. No personalized classifier or subject-specific deployment rule was trained.

The strongest single Error-1 feature was gyroscope-magnitude SD from sensor 7, left tibialis anterior, with absolute AUC **0.667**, raw p **4.66 × 10⁻¹⁵**, and BH q **1.38 × 10⁻¹²**. Other leading signals involved sensor 8 left gastrocnemius and gyroscope extrema. These results indicate measurable but overlapping distributions. They do not prove intrinsic unobservability.

## 6. Intervention evidence and decisions

| Intervention | Fold-level evidence | Mean ± SD / difference | Statistical test | Decision |
|---|---|---|---|---|
| Richer architecture: SE + dilation + cross-attention | Accuracy folds stored in the updated paper report; full source implementation and exact paired artifact are limited | 76.65% ± 4.34% accuracy; BA 76.52% ± 4.48%; Macro-F1 76.07% ± 5.16% | No complete paired p-value artifact found | **Rejected** as current improvement |
| Temporal localization | Same five folds in representation screen | Accuracy 83.163% ± 1.843%; Wrong Recall 83.853% ± 3.704%; +2.75 pp Wrong Recall vs global | Paired one-sided Wilcoxon p = **0.0625** | **Inconclusive; not adopted** |
| Dynamic bilateral symmetry | Same five folds in representation screen | Accuracy 79.628% ± 4.100%; Wrong Recall 80.734% ± 1.835%; lower than global | Paired p = **0.5938** for Wrong Recall | **Rejected/not adopted** |
| Coordination features | Same five folds in representation screen | Accuracy 80.651% ± 1.564%; Wrong Recall 81.468% ± 3.457% | Paired p = **0.4375** for Wrong Recall | **Rejected/not adopted** |
| All tested representations | Same five folds | Accuracy 81.953% ± 1.332%; Wrong Recall 82.385% ± 3.138% | Paired p = **0.1250** for Wrong Recall | **Rejected as confirmed improvement** |
| Biomechanical feature family | Feature-level tests available; no final neural model ablation | Error-1 symmetry BA 76.42% ± 1.50% → 76.91% ± 3.21%; +0.49 pp | One-sided Wilcoxon p = **0.50** | **Inconclusive; not adopted** |
| Ensemble | Five seeds/models per outer fold; softmax probability averaging before trial collapse | 85.58% ± 3.56% accuracy; 86.06% ± 3.02% BA; 85.85% ± 3.26% Macro-F1 | No claim of superiority over a single seed without a matched paired test | **Adopted as reference stability protocol** |
| Ensemble + symmetry | Five folds, inner-CV collapse recorded as mean_prob | Fold accuracy deltas: +2.33, 0.00, −1.40, +0.93, +0.93 pp; descriptive mean +0.56 pp | Available paired comparison is not significant for the claimed improvement; treat p as inconclusive | **Inconclusive; not adopted as primary** |
| Specialist model | Fold accuracy and Error-1 recall in `results/specialist/metrics.csv` | Accuracy folds baseline: 73.49, 78.60, 73.95, 78.60, 76.28%; specialist: 73.95, 75.35, 76.28, 80.00, 76.28% | No stored formal p-value | **Inconclusive; not adopted** |

The exact intervention fold files are included under `source_artifacts/`. Where a complete paired test or complete fold-level metric set was not stored, the table explicitly marks the evidence as limited rather than reconstructing unsupported statistics.

## 7. Biomechanical and diagnostic analyses

The final feature inventory includes axis means, minima, maxima, ranges, and standard deviations for accelerometer and gyroscope channels; accelerometer and gyroscope magnitude mean, range, and standard deviation; RMS of the first difference of acceleration magnitude; bilateral absolute differences and log-ratios; temporal-third summaries; and matched-sensor correlation and normalized peak lag. The current evidence supports feature-level observability, not a final deep model improvement for every feature family.

The temporal and participant analyses are raw-data-backed diagnostics. Their exact artifacts are:

- `results/failure_mechanism/temporal_thirds_segment_diagnostics.csv`
- `results/failure_mechanism/error1_subject_variability.csv`
- `results/failure_mechanism/trial_failure_table.csv`
- `results/failure_mechanism/subject_class_diagnostics.csv`
- `results/observability/feature_tests_trial_level.csv`
- `results/observability/trial_features.csv`

The paper should use phrases such as “consistent with,” “supports the hypothesis,” and “diagnostic evidence.” It should not use “causes,” “proves,” “intrinsically unobservable,” or “subject phenotype” for these analyses.

## 8. Sensor reduction and placement audit

The current sensor sweep contains 54 configurations across the three exercises, each with five folds. However, `train_sensor_config.py` evaluates the held-out loader `vl` after every epoch, uses held-out balanced accuracy to retain `best`, and then evaluates that same loader again. Therefore, the sweep has outer-test model-selection leakage. Fixed sensor subsets do not repair this problem because epoch selection still uses the held-out fold.

Accordingly, the following artifacts are retained for provenance but must be marked **quarantined / non-final**:

- `results/sensor_study/`
- `results/sensor_study/final/all_config_summary.csv`
- `results/sensor_study/final/squat_sensor_count_table.csv`
- `results/sensor_study/final/extension_sensor_count_table.csv`
- `results/sensor_study/final/gait_sensor_count_table.csv`
- `results/sensor_study/final/squat_placement_table.csv`
- `results/sensor_study/final/extension_placement_table.csv`
- `results/sensor_study/final/gait_placement_table.csv`

No sensor-count curve or best placement should be presented as final evidence in the paper. The earlier sensor-reduction report must be relabeled as a methodological pilot or removed from the Results section. The paper can still state that a leakage audit found no admissible final sensor-reduction result in the current artifacts.

## 9. Claim-to-evidence table

| Paper claim | Exact evidence | Result | Statistical support / limitation | Status |
|---|---|---|---|---|
| The dataset contains three exercises with Correct and two wrong variants | `dataset_counts_verified.csv`; `official_label_mapping.csv`; official class table [1] | 4,831 current prepared windows; class mapping IDs 0–8 | Deterministic counts and official label names | Supported |
| Error-1 is harder than Error-2 in Squat | `OBSERVABILITY_REPORT.md`; `recall_comparison.csv` | C–E1 accuracy 72.94% vs C–E2 96.09%; E1 recall 65.88% vs E2 98.85%; ensemble recalls 73.84% vs 99.62% | Fold-level and feature-level diagnostics; not intrinsic proof | Supported with cautious wording |
| Binary failures are concentrated in Error-1 | `LITERATURE_INFORMED_PROGRESS.md`; `trial_failure_table.csv` | Wrong→Correct = 69 trials, all Error-1; Error-2 missed = 0 in recovered ensemble artifact | Artifact-specific diagnostic result | Supported |
| Error-1 varies across participants | `error1_subject_variability.csv` | Subject recall mean 59.81%, SD 37.67 pp, range 0–100% | Unequal subject trial counts; diagnostic only | Supported with limitation |
| The middle temporal third is more difficult for Error-1 | `temporal_thirds_segment_diagnostics.csv` | Error-1 recall 75.66% middle vs 86.54% early and 85.58% late | Order-based thirds; not physiological phase or causal evidence | Supported as diagnostic |
| Temporal representation is promising | `representation_summary.csv` | Wrong Recall 83.85% ± 3.70%; +2.75 pp vs global | Paired p = 0.0625 | Inconclusive, not adopted |
| Bilateral features are a confirmed improvement | `symmetry_ablation_fold.csv`; `representation_summary.csv` | Error-1 BA +0.49 pp in one exploratory path | Wilcoxon p = 0.50; neural model-level proof absent | Not supported |
| Ensemble is the primary stable reference | `baseline_B_ensemble_summary.csv`; `baseline_B_ensemble_outer_predictions.csv` | 85.58% ± 3.56% accuracy; five seeds per fold | Stored five-fold ensemble artifact | Supported as reference |
| Exercise difficulty is heterogeneous | `level1_fold_metrics.csv`; `level3_fold_metrics.csv`; per-exercise report | Level 1 99.938% accuracy; Level 3 71.193%; independent binary report shows Extension easiest and Squat Error-1 hardest | Different tasks must not be conflated; no missing confusion matrices invented | Supported with task labels |
| Sensor reduction is validated | `results/sensor_study/`; `train_sensor_config.py` | Current sweep exists but selects epoch on held-out loader | Outer-test model-selection leakage | **Not supported; quarantined** |
| Protocol was pre-registered | No registration artifact found | None | Replace with “pre-specified” or “predefined” | Not supported |

## 10. Files in this package

- `FINAL_EVIDENCE_REPORT.md`
- `dataset_counts_verified.csv`
- `official_label_mapping.csv`
- `artifact_status.csv`
- `ensemble_symmetry_test.csv`
- `source_artifacts/` containing the retained reports, fold metrics, predictions, diagnostic raw tables, manifests, and implementation files.

## References

[1]: https://pmc.ncbi.nlm.nih.gov/articles/PMC11992047/ "A Knee Rehabilitation Exercises Dataset for Postural Assessment using Wearable Sensors"

[2]: https://zenodo.org/records/12112951 "KneE-PAD dataset record"
