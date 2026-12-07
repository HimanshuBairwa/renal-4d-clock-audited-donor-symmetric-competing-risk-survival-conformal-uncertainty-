# Multiomics fusion

## Non-negotiable identifiability requirement

Fusion learns relationships among modalities and outcomes **in the same recipients**. SRTR +EXORT pooled groups +GEN03 +non-US miRNA arrays do not constitute paired multiomics. Without an outcome-labeled overlapping cohort, build independent modules/panel hypotheses but **do not fit or report a calibrated combined model**.

Each modality m has observed X_i^(m), preprocessing T_m fitted to training, availability R_im, assay/QC/version metadata and a modality model f_m. Retain static donor/recipient genotypes separately from dynamic urine/clincal variables and enforce prediction-time availability.

## Early fusion

\[
z_i=[T_{clin}(X_i^{clin}),T_{prot}(X_i^{prot}),T_{geno}(X_i^{geno}),T_{miRNA}(X_i^{miRNA})],\quad p_i=\sigma(\beta_0+z_i^T\beta).
\]

Pros: simple, permits interactions, straightforward regularization/XAI. Cons: high dimension, block-scale effects, limited overlap and modality missingness, assay batch confounding. Use block shrinkage or predefined small panels; concatenate matched observations only. No outcome-driven harmonization across unrelated cohorts.

## Intermediate fusion

\[
h_i^{(m)}=E_m(T_m(X_i^{(m)})),\quad h_i=G(h_i^{(1)},\ldots,h_i^{(M)},R_i),\quad p_i=H(h_i).
\]

Could use sparse supervised/unsupervised block summaries, shallow latent representations or justified autoencoders. Encoders and latent dimension are nested in training. Representations are not biochemical pathways by default. High-parameter cross-attention/MLPs are deferred absent substantial paired data and evidence of improvement. Unsupervised pretraining on other cohorts is methodologically separate, with assay/population compatibility and target validation required.

## Late fusion (recommended modular candidate)

Use out-of-fold base outputs s_im on development recipients, then a small regularized meta-model

\[
p_i=\sigma\{a+\sum_m R_{im} b_m\,\operatorname{logit}(\widehat p_{im})+c^TR_i\},
\]

with bounded clipping for numerical stability and validated missing-pattern handling. Availability terms can capture selection/biopsy indications; test mask-only model and site shift. Missing base predictions are not silently set to zero logit/zero risk; use a defined availability-specific strategy. Calibrate the **final fusion function**, not just each component.

A fixed weighted mixture

\[
p_i=\frac{\sum_m R_{im}w_m p_{im}}{\sum_mR_{im}w_m}
\]

is bounded but **not guaranteed calibrated**, and changing observed modalities changes model context. No weights can be learned from unpaired patients as though outputs were joint observations. If no validated modality remains, return 'not estimable', not a number.

## Nested estimation and missing modalities

Outer training →cross-fitted base models →OOF outputs →meta tuning/training →independent/cross-fitted final calibration →outer test once. Meta-model hyperparameters and any model selection require further internal resampling; OOF outputs generated with hyperparameters selected using the same validation labels can still bias selection. Reproduce the complete procedure, including tuning, in outer validation.

Within adequate paired data, compare complete-case, availability-specific models, documented imputations, missingness indicators and modality-dropout experiments. Synthetic dropout on observed real features is a robustness experiment, not evidence about the natural missingness process; do not simulate clinical patients or claim synthetic performance. Federated/transfer learning cannot solve the absence of patient-level paired labels by terminology alone.

## Required ablations

Clinical;clinical+protein;clinical+genotype;clinical+miRNA;all available;no-complement proteins;no-genetics;no-miRNA;shared-protein attribution rule;batch/center adjustment;mask-only;alternative imputation;early vslate fusion;calibrated vsuncalibrated. Compare on the same holdout patients and endpoint, report subset sizes and outcome counts. All-modality superiority over clinical baseline is an empirical question.

Sources: [Lim2024 integration pilot](https://doi.org/10.3390/ijms25105139), [ExoTRU2025](https://doi.org/10.1016/j.ekir.2025.01.036), [PROBAST+AI](https://doi.org/10.1136/bmj-2024-082505), [dataset feasibility](../03_Dataset_Research/US_Dataset_Discovery.md).
