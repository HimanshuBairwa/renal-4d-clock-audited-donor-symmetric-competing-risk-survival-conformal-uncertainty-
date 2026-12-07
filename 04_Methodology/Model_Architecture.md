# Model architecture and complexity ladder

**Recommended first model:** a prespecified regularized clinical model; then incremental matched-modality models. No fitted model/performance exists. Architecture is approval/data gated; no training on synthetic or unavailable clinical data.

## Candidate comparison

| Model | Strengths for this project | Constraints/decision |
|---|---|---|
| Logistic regression /ridge | Direct binary risk; interpretable; stable baseline | Nonlinear terms/interactions prespecified; calibration still evaluated |
| ElasticNet logistic | Small-n correlated omics shrinkage/sparsity | Selection stability and parameter tuning; default omics baseline |
| Random forest | Nonlinearities/interactions; robust tabular comparator | Small-n instability; correlated importance; probability calibration required |
| XGBoost | Regularized boosted trees; flexible tabular interactions | Shallow constrained search; early stopping training-only; no inherent calibration guarantee |
| LightGBM | Efficient boosting/categorical support | Leaf-wise flexibility can overfit tiny cohorts; min-leaf/leaf-count controls; current API verification incomplete |
| CatBoost | Categorical handling/ordered boosting | Small event counts still limit complexity; leakage from time/ID categories not solved; current API verification incomplete |
| MLP | Potential learned joint representation | Not first-line with tiny high-dimensional EV datasets; justify parameters/data and independently validate |
| Stacking | Combines complementary base models | OOF predictions required; nested meta/calibration stage expensive and data hungry |
| Late fusion | Modular assay/missing-modality handling | Needs actual paired labeled overlap to learn combination weights |
| Intermediate fusion | Latent multimodal representations | Adds identifiability/overfitting and missing-pattern risks; only after sufficient paired data |
| Cox/penalized survival | Censored graft failure; interpretable relative hazards | Proportional hazards/absolute-risk baseline and competing death must be addressed |
| Discrete-time hazards /cause-specific models | Horizon probabilities and time-varying risk | Enough events/time bins; evaluate competing-risk incidence/calibration |

'ElasticNet' here primarily means **penalized logistic/survival modeling**, not an ordinary continuous-outcome ElasticNet regressor used as a probability model. No classifier is chosen for prestige. A systematic comparison does not require implementing every candidate immediately.

## Baseline structure

\[
\eta_i=\beta_0+f_{clin}(X_i^{clin}),\quad p_i=\sigma(\eta_i).
\]

Add justified modality terms sequentially

\[
\eta_i=\beta_0+f_{clin}+f_{prot}+f_{geno}+f_{miRNA},
\]

with block-specific shrinkage and, if supported, a small prespecified interaction set. A clinical-only comparator must use the same eligible paired cohort as the multimodal model to attribute incremental value to biomarkers rather than different patients.

For boosted trees

\[
\eta(x)=\sum_{k=1}^K f_k(x),\quad
\mathcal L=\sum_i\ell(y_i,\eta_i)+\sum_k\Omega(f_k),
\]

with depth/leaves, number of trees, learning rate, sample/feature subsampling and regularization tuned internally. Early stopping cannot watch the final test set. Missing-value handling in a library is not a scientific missingness mechanism analysis.

## Complexity gates

1. Reproduce clinical baseline and ascertainment/sampling rules.
2. Add one paired block at a time; evaluate OOF discrimination, Brier/log loss and calibration uncertainty.
3. Compare regularized logistic versus one constrained tree model. Add other boosters only if compute and event counts support a meaningful prespecified comparison.
4. Evaluate fusion after real matched overlap, not pseudopairing.
5. Deep/intermediate models only if sample-size rationale, substantial independent patients/events, strong baseline improvement and external validation justify them.

No fixed sample-size cutoff guarantees deep learning validity. Report model parameter count, events, learning curves, uncertainty and sensitivity. Few-event cohorts remain exploratory even with nested CV; resampling does not create information.

Sources: [sklearn leakage/calibration docs](https://scikit-learn.org/stable/common_pitfalls.html), [XGBoost official docs](https://xgboost.readthedocs.io/en/stable/), [LightGBM official docs](https://lightgbm.readthedocs.io/en/stable/), [CatBoost official docs](https://catboost.ai/docs/), [clinical ML comparison](https://doi.org/10.1016/j.jclinepi.2019.02.004), [sample-size primer](https://pmc.ncbi.nlm.nih.gov/articles/PMC12106283/). Context7 scikit-learn/SHAP docs were fetched; XGBoost resolved but its documentation query was permission-classifier blocked; LightGBM/CatBoost resolution attempts were likewise blocked. Booster comparison is algorithm-level research only; no unverified API syntax is implemented.
