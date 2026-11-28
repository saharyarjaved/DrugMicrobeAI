# DrugMicrobeAI — Reproducibility Record

## Benchmark

Source interaction pairs:
- 2,471 unique drug–microbe pairs
- 1,379 drugs
- 175 microbes

Canonical split:
- Train: 3,460 samples
  - 1,730 positive
  - 1,730 pseudo-negative
- Validation: 742 samples
  - 371 positive
  - 371 pseudo-negative
- Test: 740 samples
  - 370 positive
  - 370 pseudo-negative

The task is transductive edge prediction. Negative samples are unobserved/pseudo-negative pairs and must not be interpreted as confirmed biological non-interactions.

## Integrity checks

The final integrity audit passed all checks:

- Train/validation pair overlap: 0
- Train/test pair overlap: 0
- Validation/test pair overlap: 0
- Duplicate source pairs: 0
- Conflicting source labels: 0
- Known-positive pairs incorrectly used as pseudo-negatives: 0
- Validation positives already present in training: 0
- Test positives already present in training: 0

## Experimental design

Models:
1. GCN
2. GAT
3. HaGAT
4. Hierarchical-HaGAT
5. Hierarchical-HaGAT without relation attention
6. Hierarchical-HaGAT without second message passing

Random seeds:
- 42
- 52
- 62
- 72
- 82

Total canonical model/seed result rows:
- 30
- 6 models × 5 seeds

Primary metrics:
- ROC-AUC
- PR-AUC / Average Precision
- F1 at threshold 0.50
- F1 at validation-selected threshold

Statistical analysis:
- paired t-tests across seeds
- Cohen's dz
- Holm multiple-comparison correction

## Final full-model result

Hierarchical-HaGAT, mean ± sample SD over 5 seeds:

- ROC-AUC: 0.9413 ± 0.0025
- PR-AUC: 0.9244 ± 0.0041
- F1@0.50: 0.8649 ± 0.0266
- F1@Val: 0.8664 ± 0.0277

## Ablation findings

Removing the second message-passing stage:

- ROC-AUC: 0.9381 ± 0.0023
- Full-model advantage: +0.0031 ROC-AUC
- Holm-adjusted paired p-value: 0.0446
- Cohen's dz: 3.117

Removing relation attention:

- ROC-AUC: 0.9420 ± 0.0029
- PR-AUC: 0.9293 ± 0.0038
- However, F1 becomes highly seed-sensitive.

Therefore, the second message-passing stage has the clearest statistical evidence of contribution. Relation attention should not be described as improving raw ranking metrics.

## Degree/popularity baseline

Leakage-safe training-graph degree heuristics:

- Microbe Degree ROC-AUC: 0.928740
- Combined Degree ROC-AUC: 0.938068
- Drug Degree ROC-AUC: 0.626771

Hierarchical-HaGAT vs Combined Degree:

- ROC-AUC: 0.942038 vs 0.938068
- Difference: +0.003970
- Paired bootstrap 95% CI: [-0.004935, 0.012782]

Average Precision:

- Hierarchical-HaGAT: 0.924391
- Combined Degree: 0.919917
- Difference: +0.004474
- Paired bootstrap 95% CI: [-0.010460, 0.019784]

The bootstrap intervals include zero. Therefore, the current benchmark does not establish a statistically robust advantage over the combined-degree heuristic.

## Error analysis

Test set:
- Correct: 658
- False negatives: 52
- False positives: 30
- Overall error rate: 11.08%

No high-confidence errors were observed using the predefined extreme score checks.

The model also shows strong association between node degree and prediction score:
- Microbe degree vs mean prediction probability: Spearman rho = 0.913624
- Drug degree vs mean prediction probability: Spearman rho = 0.317048

Multivariable analysis showed degree-associated error-type behavior, even after controlling for the opposite node degree.

Among observed positives:
- Microbe degree -> false-negative odds: OR ≈ 0.073
- Drug degree -> false-negative odds: OR ≈ 0.194 in the robustness analysis

Among pseudo-negatives:
- Microbe degree -> false-positive odds: OR ≈ 13.297
- Drug degree -> false-positive odds: OR ≈ 19.004 in the robustness analysis

These are associations with benchmark prediction behavior, not proof of biological causation.

## Limitations

1. Negative labels are constructed pseudo-negatives rather than experimentally confirmed non-interactions.
2. The benchmark is transductive; it does not establish cold-start performance for unseen drugs or microbes.
3. Strong node-degree signal is present, so degree/popularity is an important benchmark confounder.
4. The apparent advantage of Hierarchical-HaGAT over the combined-degree heuristic is not statistically established by the paired bootstrap.
5. Some error-concentration strata contain small numbers of test pairs and should not be over-interpreted biologically.
6. Biological external validation is still required before making strong claims about novel interactions.

## Reproducibility files

Dataset hashes:
`results/reproducibility_file_hashes.csv`

Canonical metrics:
`results/canonical_5seed_model_metrics.csv`

Statistical comparison:
`results/final_statistical_comparison.csv`
`results/final_paired_tests.csv`

Degree baseline:
`results/degree_popularity_baselines.csv`
`results/hagat_vs_degree_bootstrap.csv`

Error analysis:
`results/hierarchical_hagat_error_profile.csv`
`results/error_analysis_with_training_degree.csv`

Publication tables:
`results/publication_table_1_model_comparison.csv`
`results/publication_table_2_ablation.csv`
`results/publication_table_3_statistics.csv`
`results/publication_table_4_degree_analysis.csv`
`results/publication_table_5_error_cases.csv`

Frozen Python environment:
`requirements_freeze.txt`

## Dataset SHA256

interactions_clean.csv
`ade17713dd1ed545aaedca1643eadc2523351b38bd3b557ceeba53e5c74d16a8`

train.csv
`87d5b61d61e8a6bf68d26538c77ae6f3f376fcd59b293ff6ddb52d2f75e8914f`

val.csv
`51a5848fa8f5a671ffe75f1ba41daa26de11f04f7c5a9916b5473f1108ab94a1`

test.csv
`a24da22dc2c575eafab6502cc135e8b5824b80dc238c5b83ffd501e48a3c41fa`
