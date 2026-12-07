import os
from pathlib import Path
import numpy as np, pandas as pd, json, shutil
from scipy.stats import wilcoxon
ROOT=Path(os.environ.get('SQUAT_ROOT','squat_experiments')).expanduser()
if not ROOT.exists():
    raise SystemExit(f'Experiment artifacts not found at {ROOT}. Set SQUAT_ROOT to the directory that holds deep_data/, reference_latest/ and results/.')
OUT=ROOT/'final_evidence_package'; OUT.mkdir(exist_ok=True)
# Dataset counts from current prepared arrays.
raw=np.load(ROOT/'deep_data/labels.npy'); tids=np.load(ROOT/'deep_data/trial_ids.npy',allow_pickle=True); subs=np.load(ROOT/'deep_data/subjects.npy',allow_pickle=True)
labels={0:('Squat','Correct','Correct'),1:('Squat','Squat_WT','Error-1'),2:('Squat','Squat_FL','Error-2'),3:('Extension','Correct','Correct'),4:('Extension','Extension_NF','Error-1'),5:('Extension','Extension_LL','Error-2'),6:('Gait','Correct','Correct'),7:('Gait','Gait_NF','Error-1'),8:('Gait','Gait_HA','Error-2')}
rows=[]
for ex in ['Squat','Extension','Gait']:
 m=np.array([labels[int(x)][0]==ex for x in raw]); rr=raw[m]; rows.append({'Exercise':ex,'Participants':len(np.unique(subs[m])),'Trials':len(np.unique(tids[m])),'Windows':int(m.sum()),'Correct':int(sum(labels[int(x)][2]=='Correct' for x in rr)),'Error-1':int(sum(labels[int(x)][2]=='Error-1' for x in rr)),'Error-2':int(sum(labels[int(x)][2]=='Error-2' for x in rr))})
pd.DataFrame(rows).to_csv(OUT/'dataset_counts_verified.csv',index=False)
pd.DataFrame([{'raw_label':k,'exercise':v[0],'official_class':v[1],'paper_alias':v[2],'binary_label':'Correct' if v[2]=='Correct' else 'Wrong'} for k,v in labels.items()]).to_csv(OUT/'official_label_mapping.csv',index=False)
# Exact available intervention paired comparison.
sig=pd.read_csv(ROOT/'reference_latest/significance_fold_metrics.csv'); d=sig.delta_fusion_minus_baseline.values; p=float(wilcoxon(d,alternative='greater',zero_method='wilcox').pvalue); pd.DataFrame([{'comparison':'Ensemble + symmetry vs baseline ensemble','fold_deltas':'; '.join(f'{x*100:.2f} pp' for x in d),'mean_delta_pp':d.mean()*100,'wilcoxon_greater_p':p,'decision':'inconclusive; small descriptive gain, not statistically confirmed','source_csv':'reference_latest/significance_fold_metrics.csv'}]).to_csv(OUT/'ensemble_symmetry_test.csv',index=False)
# Copy existing source artifacts, preserving their relative path.
files=['reference_latest/baseline_B_ensemble_summary.csv','reference_latest/baseline_B_ensemble_outer_predictions.csv','reference_latest/significance_fold_metrics.csv','reference_latest/recall_comparison.csv','reference_latest/ensemble_plus_symmetry_fold_metrics.csv','reference_latest/FINAL_COMPARISON_REPORT.md','reference_latest/STEP2_DATA_STRUCTURE_AUDIT.md','package/PER_EXERCISE_BINARY_REPORT.md','package/squat_v2_results/outer_metrics.csv','package/squat_v2_results/outer_predictions.csv','results/binary_representation/exact_binary_baseline_fold.csv','results/binary_representation/representation_fold_metrics.csv','results/binary_representation/representation_summary.csv','results/binary_representation/nested_sensor_pair_selection_fold.csv','results/binary_representation/FINAL_BINARY_SQUAT_REPORT.md','results/specialist/metrics.csv','results/specialist/paired.csv','results/observability/baseline_pair_metrics_fold.csv','results/observability/symmetry_ablation_fold.csv','results/observability/feature_tests_trial_level.csv','results/observability/sensor_placement_rank_C_vs_E1.csv','results/failure_mechanism/trial_failure_table.csv','results/failure_mechanism/error_direction_counts.csv','results/failure_mechanism/wrong_to_correct_breakdown.csv','results/failure_mechanism/temporal_thirds_segment_diagnostics.csv','results/failure_mechanism/error1_subject_variability.csv','results/failure_mechanism/subject_class_diagnostics.csv','results/levels/level1_fold_metrics.csv','results/levels/level3_fold_metrics.csv','results/levels/levels_summary.csv','train_multimodal_dl.py','train_levels.py','train_sensor_config.py','results/paper_assets/fig_e_baseline_architecture.mmd','results/paper_assets/fig_e_baseline_architecture.png']
for rel in files:
 p=ROOT/rel
 if p.exists(): dest=OUT/'source_artifacts'/rel; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,dest)
# Status table with explicit sensor audit.
status=[
 ['Dataset counts','verified','dataset_counts_verified.csv + official_label_mapping.csv','4831 current prepared windows; historical 4833 memmap shape differs by two omitted invalid/short recordings.'],
 ['Main baseline ensemble','verified as stored reference','source_artifacts/reference_latest/baseline_B_ensemble_summary.csv; *_outer_predictions.csv','85.58% accuracy, 86.06% BA, 85.85% Macro-F1; five-fold ensemble reference.'],
 ['Binary fold metrics','verified as stored artifact','source_artifacts/results/binary_representation/exact_binary_baseline_fold.csv','Five fold direct binary collapse; not a per-exercise three-model matrix.'],
 ['Error-1/2 diagnostics','verified diagnostic','source_artifacts/results/observability/*; source_artifacts/results/failure_mechanism/*','Supports difficulty/variability claims, not intrinsic or causal claims.'],
 ['Exercise identification','verified limited','source_artifacts/results/levels/level1_fold_metrics.csv','Fold metrics available; confusion matrix not stored.'],
 ['Nine-class joint task','verified limited','source_artifacts/results/levels/level3_fold_metrics.csv','Fold metrics available; confusion matrix not stored.'],
 ['Interventions','verified exploratory/limited','source_artifacts/results/binary_representation/*; source_artifacts/reference_latest/*','Some fold metrics and p-values available; richer architecture and biomechanical model-level comparisons are not fully traceable.'],
 ['Sensor reduction','quarantined — do not report as final','results/sensor_study/*; train_sensor_config.py','Outer held-out loader `vl` was evaluated every epoch and used to retain best state; this is test-informed model selection.'],
 ['Terminology','verified editorial decision','final_evidence_package/FINAL_EVIDENCE_REPORT.md','No registration record found; use pre-specified or predefined, not pre-registered.']]
pd.DataFrame(status,columns=['area','status','artifact','basis']).to_csv(OUT/'artifact_status.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False)); print('ensemble symmetry one-sided Wilcoxon p=',p)
