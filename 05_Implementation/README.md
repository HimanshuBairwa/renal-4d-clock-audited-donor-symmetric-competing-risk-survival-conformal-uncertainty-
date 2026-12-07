# Unified transplant-surveillance research implementation

**Executable now.** The five-step directive supersedes the previous planning gate. This directory contains the real input adapters, mathematical solvers, fit/evaluate code and pytest suite. The old design brief below is kept for historical context, not as a prohibition on running these benchmarks. [Results, denominators and limitations](../06_Experiments/Unified/RESULTS.md) · [JSON outputs](../06_Experiments/Unified/results/) · [figure](../07_Results/Figures/Unified_forecast_contrasts.svg).

## V4 additive runs

[Locked protocol](../06_Experiments/Unified/V4_PROTOCOL.md) · [execution ledger](../10_Session_Continuity/V4_Execution_Ledger.md). Use `run.py --v4 ID save` to create missing aggregate artifacts, then `run.py --v4 ID check` to refit and compare them byte-for-byte. IDs: `renal_esrd_v4`, `simplex_duality_v4`, `rashomon_spectral_v4`, `conformal_survival_v4`. Omitting the mode means `save` for these IDs only. Every fit is single-threaded; finish one interpreter before starting another. No endpoint data are written between fits. `release_v4.py check` compares the table supplement and inventory; it does **not** refit an experiment. `reproduce.py` does refit, and checks both manuscript formats at the end. `[KIDPAN NOT SUPPLIED]`.

## Run

From the project root in Git Bash, using the existing read-only scientific environment used in this run:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY='C:/Users/kamle/research-project/.venv/Scripts/python.exe'
"$PY" -I -B -m pytest -q -p no:cacheprovider
"$PY" -I -B 06_Experiments/Unified/run.py molecular check
"$PY" -I -B 06_Experiments/Unified/reproduce.py
```

`run.py EXPERIMENT save` creates **only missing** aggregate JSON and SVG/PNG outputs, rejecting differing existing bytes; `check` independently fetches or rereads inputs, refits, recalculates metrics/CIs, rerenders and compares bytes. `summary` computes hashes without persisting files. Experiments: `molecular`, `molecular_weeks`, `polytope`, `thoracic`, `thoracic_sensitivity`, `uae`, `geo230858`, `geo142667`, `zenodo`, `zenodo_views`. `contrast_figure.py check` verifies the additional combined figure. Full reproduction requires the authorized original STAR ZIP and access to the listed public sources. On another machine create an approved isolated environment using [requirements.lock.txt](requirements.lock.txt); this run installed nothing. Cross-version/platform bit equality is not promised.

### Operator and uncertainty experiments (v3)

`run.py NAME save|check` accepts `unified_semigroup_v3`, `geo_coalition_v3`, `uae_monotone_v2` and `thoracic_conformal_manski`. See the [pre-fit design](../06_Experiments/Unified/V3_PROTOCOL.md). `semigroup_v3.py` uses an exact interval sweep to evaluate TV at every clock-grid point on a root-sphere arc, never a fit on the test person. `coalition_v3.py` restricts value tables to unions of whole groups; `survival_v3.py` integrates pooled person-period hazards; `clinical_v3.py` separates endpoint completion sets from conformal outcome intervals. Numerical intermediates and individual attributions remain in RAM. Figures render as vector SVGs and 240-DPI PNGs. Default `reproduce.py` now sequentially verifies the baseline, v2, v3 and current manuscript, including the pinned files for the original 49 tests. No raw paths or releases should be changed to make a replay pass.

### Additive v2 experiments

From the same root, use the pinned interpreter above, with `export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`. Run the commands sequentially; do not fit the registry concurrently with other jobs.

```bash
for exp in molecular_v2 zenodo_microbiome geo_v2 thoracic_tx90; do
  "$PY" -I -B 06_Experiments/Unified/run.py "$exp" check || exit 1
done
"$PY" -I -B 06_Experiments/Unified/manuscript.py check
```

`compositional_v2.py` shares double-exclusion selection, true arithmetic and normalized-root anchors, causal CLR history and recipient-paired intervals across the two compositional studies. `public_sources.py` verifies the three allowlisted microbiome members before a keyed join. `public_benchmarks.py` runs paired sign/magnitude controls and train-only scaling; `thoracic_sensitivity.py` refuses to invent a transplant origin. `reproduce.py` verifies the original 32 named artifacts and pinned digest before the separately named v2/v3 families; no untested glob is counted. The manuscript renderer preserves numeric JSON tokens from saved results. [Latest results](../06_Experiments/Unified/RESULTS.md).

| Module | Implemented contract |
|---|---|
| `riemannian_ou.py` | Unit-root sphere exp/log/SLERP, fixed zero handling for CLR memory, all observed ordered pairs, nested leave-one-person-out sufficient statistics, paired person bootstrap, both nominal clocks, separate smoothing. Uses the original digested public-workbook retrieval; the earlier locked probe is unmodified. |
| `polytope_xai.py` | Feasible LP min/max for any contrast, monotone affine logits, threshold-tree/finite-forest leaf intersections, conditional Lipschitz outer certificates for general scalar functions, rankable assays under explicitly supplied probability prior and measurement law. Reject unsupported black boxes. |
| `cohort_audit.py` | Immutable ZIP hash, audited person/episode/form grain, mixed date parsing, original and hypothetical retyped A/B/DR mismatches, duplicate-join protection and person GroupKFold. |
| `landmark_builder.py` | As-of form histories; first validated alive/functioning observation +365 d; reported event/death/censor; fixed query-horizon and separately labeled observed-gap lab tasks. |
| `dual_regime_forecaster.py` | Persistence and fixed/selected scalar OU, continuous-time residual absolute-loss HistGB, held-out person-macro MAE and paired intervals. |
| `competing_risk_cif.py`, `calibration.py` | Piecewise exponential competing hazards with partial person-time; exact interval CIF integration; censor weights, development-only Platt/isotonic fits, Brier/slope/CITL/ECE/ROC/PR. |
| `clinical_benchmark.py`, `thoracic_sensitivity.py` | Matched cohort ablations; HLA retyping envelopes/budgets; real proxy bootstraps, actual native TreeSHAP, Aalen–Johansen baseline, event-order sensitivity, patient-cluster paired Brier contrasts. |
| `public_sources.py`, `public_benchmarks.py` | Separate UAE/GEO/Zenodo loaders. Censor-aware UAE survival-function attribution and raw native TreeSHAP; prespecified GEO groups plus size-matched random controls; bounded range/CRC checks of Zenodo metadata and serum workbooks. |
| `experiment_io.py` | Deterministic serialization and figures, environment recording, exclusive/non-overwriting output and exact replay comparison. |
| `tests/` | Analytic arithmetic and schema fixtures, explicit outer/inner exclusions, strict chronology, group boundaries, CIF mass, early censoring, calibration weights, LP infeasibility/tree thresholds, risk certificates, missing assay and attribution additivity. No fabricated clinical patients are used to train any benchmark. |

Raw participant tables and fitted individual predictions are not persisted here. Public cohorts are independent; the thoracic fit is cross-organ and is **not** a kidney model. The dated source tables do not authorize deployment, treatment or unrestricted secondary linkage. Earlier Context7 guidance is historical: the Context7 MCP required reauthorization in this run; APIs were exercised on the pinned installed libraries. Agent execution was unavailable, and the implementation was completed inline.

## Historical implementation blueprint (before the executable benchmark)

## Proposed deep modules

| Planned module | Input | Output / contract | Must reject |
|---|---|---|---|
| acquisition_manifest | Approved local source packages and dictionaries | Original filename/URL/release/license/size/hash manifest | Restricted or unidentified source; accidental overwrite |
| cohort_audit | Patient/episode/visit/specimen/assay/outcome tables | Counts; join cardinality; missingness; timing; geography; event/censor audit | No usable IDs/times; unpaired cohorts represented asmatched |
| endpoint_builder | Clinician-approved definition/horizon plus observed followup | Label or time/event/censor representation with provenance | Future-data predictors; unknown status turnednegative |
| clinical_preprocessor | Training clinical block and coding dictionary | Fitted transform with units/encoding/imputation metadata | Holdout fit; unresolved sentinels/units |
| proteomics_preprocessor | Training assay/QC and analyte-form annotations | Fold-local protein features with compartment/LOD/batch metadata | C4peptiderelabeledC4d;failedQC relabeledzero |
| genotype_preprocessor | Donor/recipient doses/build/QC/reference | Harmonized variant features and training/reference ancestry projection | Missing genotype=wildtype;ambiguousalleles;unapproved linkage |
| mirna_preprocessor | Training counts/Ct/platform/controls | Platform-appropriate normalized features and stable-control record | MixingcountandCtunits;globaloutcomesupervised filtering |
| selection | Training features/labels and external candidate panel | Fitted regularized/selected feature view;stability record | Selection usingholdoutlabels |
| model_factory | Frozen task/candidate/search spec | Clinical and modality models | Wrongendpoint model;unboundedcomplexitywithfewevents |
| fusion | Actual matched labeledOOFbase outputs plusavailability | Regularized joint predictor | In-sample stacking;fictionalpatient matching |
| calibration | Disjoint/cross-fitteddevelopment predictions | Calibrated fullfunction and method record | Fittingusingfinaltestlabels;censoredbinarymislabels |
| evaluation | Frozenheld-out predictions and validfollowup | Metrics/CIs/calibration/netbenefit + counts | Undefineddenominatorssilentlyzero;thresholdcherrypicking |
| explainability | Actual reportedfullfunction/reference/features | Scale/additivity-checked local/global attribution | BaseTreeSHAPpassedoffascalibratedfusionexplanation |
| pathway_summary | Attribution +prespecifiedcompartment/formevidence map | Signed/magnitude/shared/unresolved associations | Automaticactivepathwayor treatmentrecommendation |
| reporting | Model/version/validation/uncertainty/evidence | Research report with approvedscope | Clinicaldeploymentor causalclaim withoutvalidation |

## Build sequence after approval/data audit

1. Inspect actual source files; record approvals/security constraints; establish a local isolated Python environment after auditing existing environments. Do not install into system Python blindly.
2. Implement **tests first** for cohort join/timing/outcome gates, pure metric math and noncausal pathway aggregation. Simple numerical unit fixtures are permitted for software logic only; **never train a clinical model on fabricated/simulated patients**.
3. Implement audit and endpoint modules; run on approved real data. Stop if geographic/ID/time/outcome/modality criteria fail.
4. Implement leakage-safe clinical baseline and grouped/temporal/center splits; pin verified current dependencies and record seeds/version/configuration.
5. Add modality preprocessing/selection inside folds with assay validation; implement one regularized and one constrained tree comparison.
6. Add fusion only on actual overlap; include fully nested tuning and calibration. Preserve same-cohort baseline comparisons.
7. Implement metrics/cluster CIs/calibration/DCA; no action threshold until a clinician-approved range is supplied.
8. Explain actual fullriskfunction; testadditivity/shared-feature conservation/outputscale; export noactivation/causalityclaims.
9. Run external/silentprospective validation; clinicianreview before impact study or clinical use.

## Required test inventory (not yet implemented/executed)

- Duplicate/many-to-manyjoins;samepatient acrossfolds;shared-donorclusters;futurelab selection.
- Censored outcome notnegative;deathcompetes;missingfollowup;timed assays unavailable atlandmark.
- Missing modality patterns;no validmodality;unseenbatch/category;LODvsfailure;staticgenotype linkage.
- Fold-local fit instrumentation;RFE/SHAPselection inside training;OOF stacking;calibrationdisjointness.
- Brier/logloss confusion metrics on analytically known boundary cases;undefineddenominator handling.
- SHAP output scale and additivity;calibrationnonlinearity;sharedpathwayweight conservation;unresolved evidence.
- Manifest/originalfilename preservation;license/security references;no secrets or directidentifiers in reports.

## Reproduction resources

Current scikit-learn and SHAP documentation fetched through Context7; GitHub search found research repositories, not validated project-ready models. Candidate repos: [Dynamic_Pred_SubAR](https://github.com/YJ7599/Dynamic_Pred_SubAR) and [methods-review-kidney-transplant-prediction](https://github.com/Yinghui-Wei-team/methods-review-kidney-transplant-prediction). Only repository discovery metadata was read; no source-code/license/security review or execution. Do not clone/run downloaded code from an untrusted working directory.

The existing installed universal-research client can support future bounded metadata retrieval, but its current-session CLI-introspection batch was blocked. Its existence/history is not a successful current run. Exact already-executed API query semantics are in 09_References/RETRIEVAL_COMMANDS.md.
