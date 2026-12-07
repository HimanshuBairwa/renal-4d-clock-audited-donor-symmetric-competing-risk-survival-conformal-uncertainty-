# Probability calibration

Risk output must identify endpoint, landmark, horizon, cohort and function version. AUC, a score or a softmax/sigmoid value alone does not demonstrate calibration.

## Binary complete-followup setting

Logistic model p=σ(η) yields a probability under its model assumptions; still evaluate out-of-sample calibration. Given raw score s, Platt/sigmoid mapping

\[
\widehat p=\sigma(a+bs),
\]

fits a and b using disjoint or properly cross-fitted **development-only calibration data**. Isotonic fits nondecreasing g minimizing squared error

\[
\widehat g=\arg\min_{g\uparrow}\sum_i(y_i-g(s_i))^2.
\]

Sigmoid is parsimonious; isotonic is flexible but unstable with little calibration information. Current scikit-learn docs warn isotonic may overfit when calibration n≪1000; **1000 is a documentation heuristic, not a clinical minimum or a guarantee**, and event count/risk coverage matter too. Small transplant cohorts may not justify post-hoc calibration complexity beyond intercept updating; assess uncertainty and original model calibration rather than assuming every model needs isotonic.

## Calibration evaluation

Fit on held-out predictions for evaluation only

\[
\operatorname{logit}P(Y=1)=\alpha+\beta\operatorname{logit}(\widehat p).
\]

Ideal intercept0 and slope1. Calibration-in-the-large uses slope fixed1 (offset); joint intercept/slope intercept is not identical to the offset estimate. Slope<1 often indicates overly extreme predictions, but interpretation depends on population/model/selection. Report CIs, mean predicted risk vs observed event proportion, flexible reliability curve, risk histogram/rug, and uncertainty where predictions are rare. Do not equate a nonsignificant test with good calibration or rely only on binned ECE.

\[
BS=\frac1n\sum_i(\widehat p_i-y_i)^2,\quad
LL=-\frac1n\sum_i[y_i\log\widehat p_i+(1-y_i)\log(1-\widehat p_i)].
\]

Brier/log loss assess overall probability quality, not pure calibration in isolation; outcome prevalence affects Brier. Compare with constant-prevalence and clinical-baseline predictions fitted on development data.

## Leakage-safe sequence

Outer-training pipeline includes feature selection/tuning; obtain internal OOF scores or a disjoint calibration set; fit calibrator there; evaluate frozen full predictor on outer test. If the selected base model was chosen using calibration labels, account for that selection in nested resampling. Never calibrate/test on the same subjects. A final held-out external cohort is first evaluated unchanged; if used for recalibration, label it updating data and require new validation of the updated model.

Current docs describe `CalibratedClassifierCV` and `FrozenEstimator` for already-fitted estimators with **manually disjoint fit/calibration data**. Version-dependent APIs must be pinned/tested during implementation; no estimator code is currently fitted. Sigmoid/isotonic methods apply to binary classifications; survival/competing-risk calibration needs a dedicated method.

## Censoring/competing events

Use horizon-specific IPCW/pseudo-observation/appropriate survival calibration under stated assumptions, with censoring estimated in the correct validation population and handled conditionally if required. Plot predicted **graft-failure CIF** against observed Aalen–Johansen incidence when death competes. Do not apply a binary Platt calibrator to censored labels treated as0. Cause-specific hazards must be combined into CIF; death-censored risk and real-world incidence are different estimands.

## Clinical use

No10–30% action threshold is implemented. Thresholds require prespecified clinical actions, harms, prevalence, calibrated endpoint/horizon risk and net-benefit evaluation. Low predicted risk is not evidence of absent complement activation. [iBox2026](https://doi.org/10.1136/bmjmed-2025-002088) demonstrates external calibration differences despite strong C-index.

Sources: [official calibration user guide](https://scikit-learn.org/stable/modules/calibration.html), [CalibratedClassifierCV](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html), [external-validation guidance](https://pmc.ncbi.nlm.nih.gov/articles/PMC10788734/), [sample-size primer](https://pmc.ncbi.nlm.nih.gov/articles/PMC12106283/). Context7 fetched these current APIs on2026-11-14; package versions in the project have not been installed/pinned yet.
