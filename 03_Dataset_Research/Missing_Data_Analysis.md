# Missing-data audit protocol — no dataset yet

No participant table has been acquired. No percentages, imputed values or missingness mechanism can be estimated now. Repository completeness ratings and study sample-size statements are not empirical missingness audits.

## Required audit after acquisition

1. Count unique recipient IDs, donor IDs, transplants, visits, specimens and modality rows; reconcile enrollment versus consented versus assayed versus analysis counts.
2. Build a recipient–landmark–specimen availability matrix. Report complete/incomplete modalities, observed outcome events, censoring, missing follow-up, center, assay batch, collection time and indication/protocol sampling. Structural absence (never assayed) is distinct from an assay failure and left-censoring below LOD.
3. Quantify missingness for every raw and derived feature within development/validation partitions and across outcomes, sites, time, donor type and ancestry. Retain separate reasons: not measured, sample unavailable, below LOD, failed QC, unknown, not applicable.
4. Examine whether sampling/assay selection depends on prior clinical injury, eGFR, proteinuria or biopsy indication. Testing driven by suspected rejection creates informative missingness; omics availability can become a proxy for clinical concern.
5. Compare available-case versus full eligible population, follow-up/censoring and outcomes; publish cohort flow and reasons for exclusion. Do not condition on future completeness to create an unrepresentative training sample.

## Planned handling and sensitivity analyses

- Baseline: training-fold median/mode imputation plus prespecified availability indicators; no learned transformation fitted globally.
- MICE: fold-local imputation, several completed training datasets; at deployment use observed predictors and a training-fitted imputation process, never the future target. Outcome-informed imputation for inferential estimation is not automatically valid for a deployable prediction pipeline. Rubin pooling concerns inference, not a license to average arbitrary fitted predictors without evaluating predictive performance.
- KNN: sensitivity only, with training-only reference neighbors, scaling, distances and k tuned internally; may be inappropriate for many correlated omics features or distinct batches.
- Proteomics: left-censoring-aware analyses as a sensitivity; do not blindly apply small-value imputation to MCAR/MAR failures. Cross-sectional DEP/MinProb pipelines in source papers are not deployable leakage-safe preprocessing recipes.
- Missing modalities: modality-specific models and availability-aware fusion; train/evaluate on observed patterns. No genotype/miRNA block may be invented from unrelated cohorts. If no outcome-labeled paired overlap exists, **do not fit the combined model**.
- Report complete-case comparison, alternative imputation/LOD handling, site-based missingness shifts, adverse missingness scenarios and availability-mask-only baseline. Multiple rows from a patient remain clustered.

Sources: [PROBAST+AI](https://doi.org/10.1136/bmj-2024-082505), [2024 external-validation guidance](https://pmc.ncbi.nlm.nih.gov/articles/PMC10788734/), [scikit-learn leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html).
