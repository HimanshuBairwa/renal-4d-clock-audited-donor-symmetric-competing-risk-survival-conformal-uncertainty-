# Technical report

## Delivered specifications

- **Data entities and time-safe joins:** 03_Dataset_Research/Data_Dictionary.md.
- **Resource feasibility, variable certainty and access:** 03_Dataset_Research/.
- **Endpoint/landmark/horizon alternatives:** 04_Methodology/Problem_Formulation.md.
- **Clinical/proteomic/genomic/miRNA preprocessing and selection:** Preprocessing.md and Feature_Selection.md.
- **Regularized baselines, tree models and fusion mathematics:** Model_Architecture.md and Multiomics_Fusion.md.
- **Probability calibration and validation:** Probability_Calibration.md, Evaluation_Metrics.md and Statistical_Validation.md.
- **Noncausal XAI, shared-pathway aggregation and orthogonal biology:** Explainable_AI.md.
- **Six Mermaid source diagrams:** Architecture_Diagrams.md; not rendered or visually verified.
- **Proposed module interfaces and test inventory:** 05_Implementation/README.md.
- **Experiment identifiers and reporting contracts:** 06_Experiments/EXPERIMENT_SPECIFICATION.md.

## Current executable runtime

[Implementation guide](../05_Implementation/README.md) · [benchmarks](../06_Experiments/Unified/RESULTS.md) · [full replay](../06_Experiments/Unified/reproduce.py). The current code fits real thoracic hazard and forecast models and isolated public-cohort models in memory, computes finite-prior assay information, constrained LP/model bounds, actual TreeSHAP and final-function survival Shapley explanations, and writes aggregate JSON/SVG/PNG only. No matched renal four-modality model or clinical deployment. See the dated verification section for full-run evidence.

## Historical runtime status (before this implementation)

There is no fitted clinical dysfunction model or deployable clinical pipeline. There **are** now three executable, read-only research probe scripts, arithmetic checks and aggregate results in [Temporal_Feasibility](../06_Experiments/Temporal_Feasibility/Feasibility_Results.md). The results concern reporting dates, public urinary spectra and an identifiability example; they are not clinical performance or pathway-validation results. Input records were not persisted to this project.

Official API reads worked through context-mode; exact queries and derived evidence were saved. An installed research-client inspection batch was blocked. Native Write/Edit persisted the authored documents. Some MCP/file-copy operations failed permission classification; those failures do not establish an authentication problem or authorize bypassing the denied action.

## Engineering constraints

Audit recipient/transplant/donor/specimen/visit cardinalities before joining tables. Predictors must be available at the landmark, including assay turnaround. Future labs, treatment changes and outcome-derived variables cannot become predictors.

Preprocessing, supervised selection, tuning, calibration and fusion belong inside the validation procedure. Stacking needs out-of-fold base predictions. Explanations of a calibrated/fused risk must target that actual wrapped function or explicitly identify a separate base-model scale.

Specify behavior for missing modalities, assay LODs, failed QC, unknown categories, unseen batches and genotype-build inconsistencies. An unavailable modality is not a fabricated measurement. Unsupported input patterns should produce a flag or an unestimable result rather than false precision.

## Reproducibility contract

Every future run must retain source release/filename/license/hash, actual dictionary mappings, patient/specimen/event/overlap counts, endpoint/horizon, package versions, seeds, partitions, search/calibration specifications and failed or negative experiments. Use trusted script locations and isolated Python import mode for untrusted downloaded inputs. Controlled clinical/genomic data require institutional approval for this OneDrive root.

## Verification scope

00_Project_Management/Verification_Report.md records filesystem, CSV/reference and basic BibTeX checks. Structural BibTeX validation is not CSL rendering or full bibliographic certification. No model test or clinical validation is claimed.
