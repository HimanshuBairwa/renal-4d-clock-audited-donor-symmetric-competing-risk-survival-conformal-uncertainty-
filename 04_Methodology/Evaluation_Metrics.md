# Evaluation metrics and clinical net benefit

All estimates require endpoint/horizon-specific held-out predictions, observed labels/follow-up and recipient-level CIs. This workspace has **no experimental metrics**.

## Binary complete-followup metrics

AUROC=P(scorepositive>scorenegative), accounting for ties; AUPRC/average precision and event prevalence reported together. AUPRC depends on prevalence; ROC discrimination does not establish probability calibration. Precision-recall definitions and interpolation must be consistent; do not conflate trapezoidal PR area and average precision.

For a **prespecified research threshold** t (not a treatment rule),

\[
Se=TP/(TP+FN),\quad Sp=TN/(TN+FP),
\quad PPV=TP/(TP+FP),\quad NPV=TN/(TN+FN).
\]

Undefined denominators remain undefined, not zero or perfect. Report confusion counts, prevalence, threshold choice source and uncertainty. Clinically enriched biopsy cohorts have different PPV/NPV from surveillance cohorts. Threshold selection and class-balancing decisions are training-only.

Probability metrics: Brier and log loss, calibration-in-the-large, calibration slope/intercept with CIs, flexible calibration plot, distribution of predicted risk and observed risk by clinically relevant range. Report both uncalibrated and calibrated models on the **same patients**. An isolated accuracy value is inadequate under class imbalance.

## Decision curves

For a binary outcome and explicitly defined action,

\[
NB(t)=TP/n-(FP/n)\,t/(1-t).
\]

Treat-none NB=0; treat-all NB=prevalence−(1−prevalence)t/(1−t). The threshold encodes relative consequences of false positives versus true positives under decision assumptions. DCA is not proof a therapy works, and 'treat' can mean further testing/referral rather than immunosuppression.

Evaluate a **clinician-approved decision range**, with uncertainty, same cohort and comparator actions; do not auto-adopt10–30% from the brief. If no action is defined, present DCA as exploratory mathematical analysis and do not interpret the maximum curve as a prescribing cutoff. Omit t=0/1 singular cases or handle limits explicitly; do not silently choose thresholds from held-out outcomes.

## Time-to-event metrics

For censored graft failure: time-dependent AUROC/C-index, horizon-specific IPCW Brier/integrated Brier on an admissible time range, calibration against appropriate observed survival/CIF and competing-risk decision curves. Report censoring distribution, minimum follow-up, risk-set size and death with functioning graft. A generic binary AUROC after excluding early censored patients can induce selection bias.

## Incremental value and robustness

Clinical vsclinical+omics on identical held-out eligibility/patients; paired differences in Brier/logloss/AUROC/AUPRC and calibration/DCA with cluster bootstrap. Add ablative comparisons and confidence intervals, not an assertion of improvement from a nominal metric. NRI/IDI are not primary evidence and can be unstable/misleading; use only with justified design and uncertainty.

Stratify where supported: center/time, age/adult-pediatric, donor type, ancestry/sex, infection/BKV, proteinuria and modality-availability patterns. Sparse subgroup estimates are exploratory; no claim of fairness from one equal-AUC number. Examine calibration/PPV/NPV and coverage in relevant groups.

Sources: [Riley external-validation2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10788734/), [TRIPOD+AI](https://doi.org/10.1136/bmj-2023-078378), [iBox2026 DCA/calibration](https://doi.org/10.1136/bmjmed-2025-002088), [official sklearn model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html). No clinical threshold has been approved.
