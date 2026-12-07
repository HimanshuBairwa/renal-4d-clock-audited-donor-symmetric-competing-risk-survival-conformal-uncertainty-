# Renal-4D v8.1: Retrospective renal evidence and a guarded kidney-transplant registry protocol

**Status: public retrospective staging; no promotion. Registry methods only in this manuscript. [PENDING A100 EXECUTION]**

## Abstract

**Objective.** Separate evidence for concurrent biopsy diagnosis, native chronic kidney disease (CKD) risk prediction, and a restricted post-transplant prediction protocol. **Methods.** We replayed the locked v8.1 public recipes on previously used partitions. Molecular comparisons used recipient-grouped splits; the native-CKD comparison used matched inverse-censoring weights. We evaluated lower time bounds separately from point risk and tested worker isolation on public synthetic data. The transplant protocol requires independently supported feature availability, donor-component splitting and competing-risk likelihood. **Results.** All nine molecular point-score gates passed. In the UAE cohort, both paired 95% intervals met the registered non-inferiority margins against Ridge. The legacy Mondrian gate failed because 2 of 122 high-risk lower bounds collapsed to the 60-month cap. No exact-rank Mondrian bound was cap-only, although 143 were only one month wide. Evaluation-only masking of two UCI laboratory fields reduced empirical label-set coverage more in the clinical-plus-lab model than in the full panel. Synthetic worker isolation reduced median peak resident memory from 339.17 to 153.57 MiB with byte-identical output. **Conclusions.** Fourteen of fifteen public gates passed; the release remains staging-only. The exact-rank diagnostics do not replace the failed gate. This report contains no transplant performance results. Evidence from a new center or forward period, and native five-seed A100 verification, remain needed.

## I. Introduction

A molecular assay collected at allograft biopsy can help classify a concurrent lesion, but that does not show it will forecast future graft failure. A native-CKD model can rank risk well at 60 months and still produce lower time bounds too narrow to be useful. After transplantation, death may preclude the renal event and a test result may not be available at the time a prediction is made. Renal-4D keeps these questions in separate evidence lanes. The point-risk comparison meets its margins; the locked legacy lower-band gate does not.

## II. Related work

Alberge et al. [1] formulate competing-risk prediction using a censoring-adjusted categorical probability score. We use that separation of event-free survival and event causes in the registry design, not as an external performance benchmark. Coemans et al. [2] model graft failure and death with donor–recipient terms; our paired-donor contrast concerns one designated additive model term, not biological donor attribution. Conformalized survival [3] and conformalized quantile regression [4] motivate rank-calibrated prediction sets. Model-assisted censoring adjustments require additional assumptions [5], so we do not transfer those guarantees to the discrete clock or to an individual conditional interval. The registry sensitivity analysis uses the treatment-odds model of Dorn et al. [6] to ask how a recorded-regimen association responds to unmeasured confounding, not to validate prescribed treatment.

## III. Methods

### A. Public molecular and CKD lanes

The three molecular evaluations reuse recipient-grouped proper, calibration and test partitions. The GSE131179 challenger is a three-base probability mixture with a monotone temperature fitted on proper out-of-fold predictions. GSE230858 combines the locked three-base mixture with a 20% opposite-tail log-ratio base fitted on proper recipients. GSE275824 retains the protected native-array recipe. AUROC and Brier use specimens; log loss is averaged by recipient. Paired bootstrap intervals resample recipients and condition on the fitted predictions. Pooled AUROC includes both within-fold and cross-fold pairs, with half credit for tied scores.

In the UAE native-CKD cohort, the point-risk model adds fixed eGFR hinges and two clinical interactions to the piecewise exponential event head; the matched Ridge comparison holds the held-out observations and censoring weights fixed. At elapsed month 60 the model reports `1 − exp(−H(60))`. The HT Brier denominator includes zero-weight unresolved observations. The prespecified paired margins are −0.005 for the AUROC difference's lower 95% endpoint and +0.002 for the Brier difference's upper 95% endpoint. Both use 3,999 paired resamples.

The rank diagnostics use a separate unexpanded six-feature event fit. In the restricted distribution `U = min(ceil(T), 60)`, bins 1–59 have mass `S(j−1) − S(j)` and bin 60 has mass `S(59)`. The first month at which the **single** cumulative mass reaches `1 − 10⁻⁹` gives the reference `L₀`, capped at 59. For observed feasible bounds `[aᵢ,bᵢ]`, the score `L₀(xᵢ) − aᵢ` bounds the latent score `L₀(xᵢ) − Uᵢ` from above. For `m` calibration records, take the split rank `k = ceil((m+1)(1−α))` at `α = 0.10`. Subtract the nonnegative part of the selected score from `L₀` and clip down to an integer in `[0,59]`; `k > m` returns full support. Pooled rank uses one calibration bank. Mondrian rank partitions by the proper-fit 0.25 quantile of terminal mass. The rank argument is marginal within exchangeable strata, not a guarantee for each recipient or a new site. Certain and possible coverage bound the empirical fraction covered under coarsening; they are not confidence intervals. The legacy model-assisted Mondrian band uses its own proper-fit strata and remains a separate release gate.

The UCI CKD control replays the canonical cross-sectional task unchanged. A separate feature audit fits preprocessing and label-set calibration within their roles. Serum creatinine (`sc`) and the deposited ordinal urine-albumin field (`al`) are masked at evaluation only in the stress condition. Diagnosis and laboratory measurement can be contemporaneous; neither the full panel nor this stress test estimates incidence.

### B. Restricted registry protocol (methods only)

![Figure 1. Pipeline and release boundary](../07_Results/Renal4D_v8_1_Dec8/Final/F1_architecture.png)

**Figure 1.** The global donor–recipient graph precedes family selection. A fold ticket follows each connected component across families. Strict history admission requires independently verified event and availability ordering `E ≤ A < t₀`, with at most 32 tokens. A pre-index collection date does not make a result available if it was reported after the index. The separate thoracic CNI (`thoracic_cni`) assessment does not backdate a regimen from a follow-up visit or feed primary training. Its date-proxy sensitivity cannot establish verified clinical availability or set a strict gate. Sources with unverified grouping are quarantined; record-level splitting would not rule out recipient overlap across roles.

The primary arm trains on kidney, living and recovery tasks. Kidney-first and balanced ablations use the same evaluation tickets but vary auxiliary supervision and sampling. The cause-specific log rate is `ηᵢ,c(t) = B(t)ᵀβₖ,c + dₖ(Dᵢ) + rᵢ,k,c(t) + uᵢ,k,c(t)` for task `k`. The clamped cubic basis `B(t)` is evaluated at locked bin midpoints. Holding the rate constant within each bin is a working likelihood, not exact integration of the spline. Over exposure `Δ`, with total rate `Λ = Σc λc`, no-event probability is `exp(−ΛΔ)` and cause probability is `(λc/Λ)(1−exp(−ΛΔ))`. A recorded event contributes survival through preceding days times its cause probability; censoring contributes completed event-free exposure. The cumulative incidence sums each bin's cause probability times survival to its start. Member probabilities are averaged after this map. The 365- and 1,825-day comparisons share eligible outcomes and weights with matched Ridge and Boost references.

For mates on the same task with identical canonical donor inputs, `dₖ(Dᵢ) − dₖ(Dⱼ) = 0` exactly. At a matched time and cause, the common spline bias also cancels. For two different positive causes `a,b` at the same day, the assignment log odds reduce to `(ηᵢ,a − ηᵢ,b) − (ηⱼ,a − ηⱼ,b)`. A cause-versus-no-event comparison instead depends on the total rate, through the one-day log-odds correction `log((exp(Λ)−1)/Λ)`, and uses actual daily logits. Cumulative incidence is not donor-invariant either. Shapley covariance with risk uses proper-reference blocks and partitions within-fold variance; between-fold variation is separate. These decompositions describe the predictor, not the biological causes of an outcome. The A0–A3 selection screen uses development data. The fixed-exposure compatibility Poisson offset is diagnostic and cannot promote a candidate.

Pooled component-max conformalized quantile regression (CQR) is the primary observed-SCr interval lane. CsC CQR subdivides by proper-fit predicted SCr, with pooled fallback when calibration components are too sparse. Coverage concerns observed measurements and supported components, not future missing labs or a complete patient trajectory. CNI evaluates a prevalent-regimen association, with death and unresolved ties in the endpoint specification. The incident negative control refits its nuisance models on its own clocked, linked subset and requires both arms on support. Recovery gives the logical interval `[K,K+m]` for observed positives and unobserved completion. SCr transfer uses a distinct source fit that excludes target components; the primary checkpoints are checked for immutability and are not a substitute for a source fit with verified isolation.

### C. Execution and release controls

The serial coordinator admits archives only after the **2,228,224 KiB** host floor, checks current executable and frozen hashes, and starts one guarded child at a time. Audit writes immutable typed arrays; fit opens only its arm's families; score uses the chosen checkpoint, prepared calibration/test inputs and matched references for one fold; merge combines fold scores without refitting. Ancillary evaluation and private rendering run outside the primary fit. Native peak RSS is polled every 250 ms, with a 1.5 GiB hard stop and a 1,100 MiB worker acceptance ceiling. These are limits, not observed registry resource figures.

## IV. Evaluation setup

GSE131179 comprises 34 allograft biopsies from 34 recipients [7]; indication-spectrum differences matter. GSE230858 has 108 urine-exosome assay specimens from 108 recipients [8]; the result is not the source study's separate validation assay. GSE275824 has 61 labeled biopsies from 22 recipients [9]; repeated recipients are kept in the same evaluation group. Its label is microvascular inflammation at scoring time, not a treatment response. UAE contributes 485 people in the native-CKD survival evaluation [10]. UCI contributes a canonical 400-row cross-sectional control [11]. GSE142667, GSE75693 and Serum remain quarantined for unverified grouping. Earlier outer receipts informed the v8.1 design; none of these comparisons is a new independent outer test.

## V. Results

**Table I. Molecular point scores on matched specimens.** Numbers are displayed to six decimals; gate logic uses full precision.

| Accession | AUROC v6 | AUROC v8.1 | Brier v6 | Brier v8.1 | Recipient log loss v6 | Recipient log loss v8.1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GSE131179 | 0.927083 | 0.972222 | 0.116181 | 0.073532 | 0.356459 | 0.251328 |
| GSE230858 | 0.780208 | 0.797569 | 0.183313 | 0.175454 | 0.557285 | 0.535432 |
| GSE275824 | 0.766150 | 0.777778 | 0.165529 | 0.157623 | 0.497574 | 0.482264 |

![Figure 2. Molecular point scores](../07_Results/Renal4D_v8_1_Dec8/Final/F2_molecular_points.png)

**Figure 2.** Points show the frozen and v8.1 scores on matched specimens; each facet has its own display range. Within this small GSE131179 series, 0.972222 corresponds to 280/288 concordance credits. That precision does not imply a clinical operating point.

![Figure 3. Paired molecular changes](../07_Results/Renal4D_v8_1_Dec8/Final/F3_molecular_changes.png)

**Figure 3.** Fixed-fit paired intervals describe v8.1 minus the frozen reference. Simultaneous AUROC intervals are shown separately where recorded. A passed point gate is not itself a superiority claim.

![Figure 4. UAE paired comparisons](../07_Results/Renal4D_v8_1_Dec8/Final/F4_uae_forest.png)

**Figure 4.** At 60 months, the point-risk model's IPCW AUROC and HT Brier were 0.910086 and 0.049469. Candidate-minus-Ridge 95% intervals were [−0.003295,+0.018281] for AUROC and [−0.003607,−0.000513] for HT Brier. Both registered non-inferiority margins were met.

**Table II. UAE lower bands.** Coverage bounds and counts are overall unless noted. Width is the interval length in months.

| Lane | Certain–possible coverage | Mean width | `L=59` | `L=60` |
| --- | ---: | ---: | ---: | ---: |
| Legacy model-assisted Mondrian | 0.907216–0.971134 | 9.509 | Not reported | 365 overall; 2/122 high-risk |
| Pooled rank | 0.913402–0.954639 | 18.200 | 0 | 0 |
| Mondrian rank | 0.938144–0.979381 | 19.097 | 143 | 0 |

![Figure 5. UAE lower-band coverage and degeneracy](../07_Results/Renal4D_v8_1_Dec8/Final/F5_uae_bands.png)

**Figure 5.** A lower bound of 59 leaves one month; 60 is cap-only. Exact-rank Mondrian left zero cap-only bounds across the full cohort, including the same 122 legacy high-risk rows. The diagnostic has a different proper-fit tier cutoff; 0/122 is a matched-subset statement, not the size of its own tier. The rank lanes are wider on average, and the ceiling of 59 mechanically prevents cap-only intervals. Neither lane changes the legacy Mondrian gate.

![Figure 6. UCI feature and capture audit](../07_Results/Renal4D_v8_1_Dec8/Final/F6_uci_audit.png)

**Figure 6.** In the separate inner audit, 30% evaluation-only masking of `sc` and `al` reduced overall coverage by about 0.100 in the clinical-plus-lab model and 0.003 in the full panel. An unchanged canonical replay and a feature-masking stress answer different questions.

![Figure 7. Synthetic process isolation](../07_Results/Renal4D_v8_1_Dec8/Final/F7_worker_isolation.png)

**Figure 7.** In three public synthetic replays, serial children preserved byte-identical output. The median largest child peak was 153.57 MiB versus 339.17 MiB for the monolith. The comparison measures process isolation on the fixture, not registry memory acceptance or expected runtime. No private STAR outcome, peak or gate verdict is included.

## VI. Limitations and release decision

The 14/15 public decision is **NO-GO for promotion** because the locked legacy Mondrian high-risk gate requires zero cap-only rows. Rank diagnostics do not substitute, including when their overall possible-coverage fraction looks better. The biopsy assays have different indication spectra and feature scales; the native-CKD deposits do not validate transplant risk. The fixed-fit resampling intervals omit refit and site uncertainty. A new independent center or forward period, a verified registry run and separate accelerator evidence would be needed for stronger conclusions. There are no private counts, schemas, weights, plots or runtime figures in this report.

## VII. Reproducibility

The [Final public staging bundle](../07_Results/Renal4D_v8_1_Dec8/Final/) contains the unrounded receipt, the [asset manifest](../07_Results/Renal4D_v8_1_Dec8/Final/staging_manifest.json), the [locked gate decisions](../07_Results/Renal4D_v8_1_Dec8/Final/V8_1_GATES.md), and the [verified A4 print proof](../07_Results/Renal4D_v8_1_Dec8/Final/Renal4D_Dec8_Staging.pdf). The TeX manuscript inputs the generated [metrics tables](../07_Results/Renal4D_v8_1_Dec8/Final/V8_1_METRICS.tex). The [public Overleaf ZIP](../07_Results/Renal4D_v8_1_Dec8/Renal4D_Final_Overleaf_Public.zip) includes those tables, the editable diagram source, and the seven figure PNGs. The Phase 2C artifacts, historical v8 receipt and 120 frozen files are unchanged.

| Artifact | SHA-256 |
| --- | --- |
| Executable bundle | `329446174f4cec7741e33b5121d96374a9026d6c51c9fa8b12fd35c4c7376eb2` |
| Locked v8.1 protocol | `8f7b82bdeeb7722c5a02566ab911505744c3e0ab0ddb430dee8c9e3e3b2c0a89` |
| Public receipt | `b0c953eb4185f9172838d1bbc1a796f740924d58d209acfc8a439c1798272679` |
| Staging manifest | `3d024d05164d2154506180ee4628f2f879adbf5bc484215f6f84ed85995dba99` |
| Edge proof PDF | `b2d25d74d0ffdcd3520fc5f4cc965498ff5ce6672c48fee33671ec3975e0c352` |
| Print verification receipt | `bde11ca176cca7e5ea88eb1c22bc869489fd8afdbcc0f22aee5febe9d36ba42d` |
| `V8_1_METRICS.tex` | `9e391cc17493cd1b8de9566f0fc37056359b6e4a960c7466b737affd19ec67f3` |
| Overleaf ZIP | `67078a8b43c925c0143a3b873ae5be69a2bc924fb3a4d8f81146b1951f877cc7` |

## References

1. J. Alberge et al., “Survival Models: Proper Scoring Rule and Stochastic Optimization with Competing Risks,” [AISTATS, 2025](https://proceedings.mlr.press/v258/alberge25a.html).
2. M. Coemans et al., “A competing risks model to estimate the risk of graft failure and patient death after kidney transplantation using continuous donor-recipient age combinations,” [AJT, 2025](https://doi.org/10.1016/j.ajt.2024.07.029).
3. E. Candès, L. Lei and Z. Ren, “Conformalized survival analysis,” [JRSS B, 2023](https://doi.org/10.1093/jrsssb/qkac004).
4. Y. Romano, E. Patterson and E. Candès, “Conformalized Quantile Regression,” [NeurIPS, 2019](https://proceedings.neurips.cc/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html).
5. R. Farina, E. Tchetgen Tchetgen, and A. K. Kuchibhotla, “Doubly robust and efficient calibration of prediction sets for right-censored time-to-event outcomes,” [Biometrika, 2026](https://doi.org/10.1093/biomet/asag036).
6. J. Dorn, K. Guo and N. Kallus, “Doubly-Valid/Doubly-Sharp Sensitivity Analysis for Causal Inference with Unmeasured Confounding,” [JASA, 2025](https://doi.org/10.1080/01621459.2024.2335588).
7. GSE131179, [NCBI GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE131179).
8. GSE230858, [NCBI GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE230858).
9. GSE275824, [NCBI GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE275824).
10. S. Al-Shamsi, D. Regmi and R. D. Govender, [PLOS ONE, 2018](https://doi.org/10.1371/journal.pone.0199920).
11. Chronic Kidney Disease, [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease).
