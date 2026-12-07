# Statistical validation and inference

## Analysis lock and estimand

Before fitting, freeze cohort eligibility, final endpoint/horizon, landmark, predictors/assay forms, missingness strategy, split/center/time rule, candidate models/search ranges, calibration plan, primary comparisons, subgroup/sensitivity analyses and decision-curve action/range. Data feasibility can change the protocol only with documented rationale, not after choosing attractive results.

## Resampling/uncertainty

- Recipient-grouped nested CV for tuning-intensive procedures; external temporal/center validation when feasible.
- For a small fixed regression model, bootstrap optimism correction may use all development data more efficiently than an arbitrary70:30split. Repeat **all learned** preprocessing/selection/tuning/calibration in each resample.
- Cluster bootstrap held-out recipients for performance/CIs; keep multiple visits and correlated predictions together. Donor/center clustering or hierarchical resampling may be required where relevant.
- Resampling test predictions alone estimates evaluation uncertainty conditional on a fitted model; repeating the entire training pipeline estimates development instability. State which uncertainty is reported.
- CV fold variability is not an independent-sample confidence interval; repeated folds are correlated. Do not pool all repeated out-of-fold rows as independent patients.
- With separation/rare outcomes or calibration fitting degeneracy, report failure/uncertainty and simplify; no artificial perfect metrics.

## Paired comparison

Compare baseline and multimodal models on the same eligible held-out individuals/landmarks. Report paired ΔBrier/Δlogloss/ΔAUROC/ΔAUPRC, calibration differences and net-benefit curves with CIs. Bootstrap handles complex repeated-patient pipelines more naturally than an unqualified DeLong test on pooled repeated visits; DeLong may be used only with appropriate independent binary observations and assumptions. No multiple-model cherry-picking of the maximum test AUC.

## Biology versus prediction inference

For differential abundance, use appropriate repeated-patient/technical covariate design and multiplicity control; report effect sizes/CIs and FDR, not only p-values. Complement/pathway enrichment must use an appropriate measured-feature universe and annotation/version, account for overlap and be labeled associative. Gene–miRNA interactions multiply hypotheses; prespecify or remain exploratory. Selected predictors' naive p-values after data-driven selection are not unbiased mechanistic inference.

## Censoring and competing risks

Document censoring assumptions and competing event. Graft failure is dialysis/retransplantation; death with functioning graft competes. Cause-specific Cox models give cause-specific hazards, not direct incidence; CIF requires both failure/death processes. Fine–Gray or discrete-time cause-specific approaches are candidate estimand-specific alternatives, not automatically best. Evaluate proportional hazards/time-varying effects, measurement times and follow-up maturity. Do not train a binary model on unobserved horizon labels.

## Small-sample decision

Use sample-size formulas/planned predictor degrees of freedom, expected prevalence/incidence, plausible R² and desired shrinkage; validation targets precision for calibration and clinically relevant risk regions. If adequate events are absent: narrow prespecified model, enlarge/extend cohort, or label results exploratory. Nested CV cannot validate a few-event model into a clinically reliable system. A deep model requires actual independently labeled data, not raw assay dimensionality.

## Reporting

TRIPOD+AI checklist for transparent reporting; PROBAST+AI appraisal for participants/data sources, predictors, outcome and analysis. Add cohort-flow, access/consent restrictions, code/version/seed/manifest, model formula, all hyperparameters, full calibration method, outcome/adjudication uncertainty, external-validation population and negative/failed experiments. Clinical impact trials follow silent validation; no prescribing recommendation from risk associations.

Sources: [TRIPOD+AI](https://doi.org/10.1136/bmj-2023-078378), [PROBAST+AI](https://doi.org/10.1136/bmj-2024-082505), [sample-size2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12106283/), [external-validation2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10788734/), [iBox2026 competing-risk/calibration](https://doi.org/10.1136/bmjmed-2025-002088).
