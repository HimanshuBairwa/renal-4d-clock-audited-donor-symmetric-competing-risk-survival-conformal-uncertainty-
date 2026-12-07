# Feature selection and stability

Selection serves predictive reproducibility, not proof of biological importance. Candidate feature count and sample size govern feasible complexity. Prefer a prespecified clinical baseline and a small external-knowledge biomarker panel before high-dimensional searches.

## Penalized objective

For fully observed binary horizon labels,

\[
\widehat\beta=\arg\min_\beta\left[-\frac1n\sum_i\{y_i\log p_i+(1-y_i)\log(1-p_i)\}
+\lambda\{\alpha\|\beta\|_1+(1-\alpha)\|\beta\|_2^2/2\}\right],
\quad p_i=\sigma(\beta_0+x_i^\top\beta).
\]

Intercept unpenalized. LASSO α=1; ridge α=0; ElasticNet blends sparsity and correlated-group retention. Standardization and λ/α selection belong inside inner training folds. Count categorical dummy terms/splines/interactions as parameters rather than only named predictors.

## Methods compared

| Method | Appropriate role | Main risk/constraint |
|---|---|---|
| LASSO | Sparse baseline/panel | Correlated features unstable; coefficient zero not biologically inactive |
| ElasticNet | Default omics regularization | α/λ tuning and stability must be reported |
| Boruta | Exploratory all-relevant RF screening via shadow features | Many fits; correlation/high-dimension/small-n instability; not a causal test |
| RFE | Secondary compact model search | Nested tuning of subset size; selection after global fit is leakage |
| SHAP-based selection | Exploratory model-specific panel comparison | Circularity/model dependence; train-only SHAP; selection inside inner loop |
| Stability selection | Selection-frequency/robustness analysis over resamples | Threshold/probability bounds depend on assumptions; not universal FDR control |
| External pathway grouping | Reduce dimension with biological prior | Shared pathways/cargo/activation labels must remain qualified |

For each resample b, record selection indicator I(j∈S_b); stability

\[
\pi_j=B^{-1}\sum_b I(j\in S_b).
\]

Report correlated group stability, direction changes, rank concordance and selected-feature overlaps. A chosen stability threshold is a prespecified design parameter, not a clinical threshold. Use a biologically justified candidate list drawn before outcomes; avoid claiming 'novel mechanism' from one selected feature.

## Pipeline/resampling order

Outer training →inner training preprocessing/quality filter →selection/tuning →inner validation score →freeze selected procedure →fit on outer training →outer test. Every supervised differential expression, univariate screen, Boruta, RFE or SHAP ranking is nested. Do not choose a global candidate list from all rejection labels and then CV the final classifier.

## Statistical and biological separation

Differential expression needs multiplicity control and appropriate repeated-patient/technical covariates; a prediction model needs unbiased out-of-sample evaluation. Neither supplies a biochemical-activation label. Do not mix FDR-adjusted laboratory discoveries with uncorrected clinical risk claims. Rare genetic features need carrier/event counts; omit unsupported high-order genotype×protein×miRNA interactions from small cohorts.

Sources: [sklearn pipeline/leakage](https://scikit-learn.org/stable/common_pitfalls.html), [sample-size primer](https://pmc.ncbi.nlm.nih.gov/articles/PMC12106283/), [PROBAST+AI](https://doi.org/10.1136/bmj-2024-082505).
