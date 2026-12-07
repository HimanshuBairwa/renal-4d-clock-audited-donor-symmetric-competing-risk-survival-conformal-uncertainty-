# Preprocessing specification

This is a fold-local, cohort-dependent design, not a fitted preprocessing pipeline. Audit actual columns/assay units before implementing; proposed canonical fields are not provider facts.

## Clinical block

Validate unknown/sentinel codes, units, plausible ranges and timestamps; distinguish missing/not applicable. Map medications to pre-landmark dose/regimen and availability, not post-rejection rescue therapy. eGFR derives from creatinine/demographics: document equation/race-free formulation and avoid pretending these are independent assays. Use fold-fitted median/mode imputation plus prespecified missingness indicators for a baseline, one-hot encoding for categories, robust/scaled continuous variables and clinically justified nonlinear terms. For regression avoid arbitrary dichotomization. Fit transforms to development data only; fixed unit conversions and reference dictionaries can be applied without learning from outcomes.

## Proteomics block

Preserve original spectra/quantification, peptide/protein identifiers, isoforms, assay calibration, isolation protocol, specimen/dilution metadata, run batch, QC and LOD. Identify positive EV markers and negative non-EV contaminants. Separate **protein abundance** from fragment/neoepitope/assembled-complex measurement. Missing detection is not measured zero or pathway inactivity.

- Apply peptide/protein identification FDR controls using documented search database/version.
- Use a prespecified protein mapping and contamination/quality criteria; total C4 peptide cannot be renamed C4d.
- Transform intensities only after interpreting zeros/LOD; specify log scale/pseudocount when appropriate, with sensitivity.
- Compare dilution normalizations (urine creatinine/osmolality/volume), EV particle count and assay loading; no single denominator is universally valid. Proteinuria and renal dysfunction can affect denominators.
- Batch adjustment is fold-fitted and cannot use holdout outcome. If unseen-batch correction is not supported, use robust QC/reference-standard approaches and held-out-batch tests, not global ComBat.
- Outcome-blind laboratory reference corrections applied prospectively differ from learning cohort normalization across held-out subjects.

Sources [MISEV2023](https://doi.org/10.1002/jev2.12404), [uEV position paper](https://doi.org/10.1002/jev2.12093), [Braun](https://doi.org/10.1002/jev2.12026), [Isaksson](https://doi.org/10.1152/ajprenal.00300.2021).

## Genomic block

Separate recipient/donor genotypes. Verify genome build, allele/strand, dosage versus hard calls, sample/variant QC, duplicate/related samples, call rates, allele frequency, Hardy–Weinberg context, imputation INFO and assay coverage. Prespecify quality thresholds based on platform and population, not this document's convenience. Align variants consistently and retain ambiguous alleles for resolution. Fit ancestry structure from development/reference data and project validation; use ancestry PCs for confounding/transportability, not biological conclusions from self-reported race. Rare variant burden analysis requires gene/variant definitions and enough carriers/events; cannot infer a missing rare variant as wild type. CFHR/C4 copy-number and structural variation may require targeted assays. A VUS is not a pathogenic-positive feature.

## miRNA block

Retain mature miRNA identifier/arm/isomiR, assay annotation version, raw counts or Ct, batch and extraction QC. RNA-seq counts, NanoString and qPCRrelative expression are not interchangeable numeric units. Use platform-appropriate library-size/control normalization, spike-ins for technical recovery and empirically stable endogenous controls; do not assume miR16 or miR103 universally stable. Account for hemolysis/infection/cellular sources. miRNA filtering/differential-selection is fold-local; target-database lists are external hypotheses, not causal labels.

[Seo2023](https://doi.org/10.3389/fimmu.2023.1190576), [Tajima2026](https://doi.org/10.1111/cts.70572).

## Missingness/leakage handling

See [Missing_Data_Analysis](../03_Dataset_Research/Missing_Data_Analysis.md). Prefer simple training-fitted baseline; investigate MICE/KNN/LOD-specific sensitivity without using future labels. Completely absent modalities cannot be reconstructed by pairing other cohorts. Every learned normalization, imputer, encoder, dimension reduction and feature selector is part of the resampling pipeline.

Deployment must handle unknown categories, missing modality patterns, out-of-range values and incompatible assay versions explicitly. Prefer refusal/flagging outside validated patterns rather than a falsely precise risk. [Official leakage documentation](https://scikit-learn.org/stable/common_pitfalls.html).
