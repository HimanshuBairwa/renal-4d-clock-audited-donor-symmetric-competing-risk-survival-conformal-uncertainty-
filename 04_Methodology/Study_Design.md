# Study design and validation partitions

## Recommended design

Observational prognostic development with prospective silent validation if actual pre-event matched samples exist. Start with a parsimonious clinical baseline; incremental EV/genetic/miRNA models follow. Cross-sectional diagnostic reproduction is a separately labeled fallback. Clinical impact/treatment intervention is a later study, not implied by observational performance.

**Development eligibility:** kidney transplant, approved US site, functioning graft at final landmark, known episode/recipient ID, lawful consent, available predictor timing and adjudicated outcomes. Decide adults/pediatric strata, retransplantation, combined-organ grafts, active infection, recurrent disease and pre-landmark rejection explicitly. Avoid excluding all difficult confounders solely to inflate accuracy; include clinically realistic differential diagnoses or report a narrowly selected population.

## Data gates

1. Authorized access and OneDrive storage suitability.
2. Actual dictionary, IDs, sampling schedule, country/center, unique recipients/events and censoring.
3. Match modalities on the same participant/episode/eligible pre-landmark specimen; report overlap diagram and event count per subset.
4. Define endpoint/reference standard/blinding. For-cause biopsy selection differs from protocol surveillance; absence of biopsy is not necessarily rejection-negative.
5. Sample-size/precision justification and prespecified candidate predictor degrees of freedom.
6. Partition before learned preprocessing. Finalize analysis protocol and training-only feature choices before inspecting holdout outcomes.

## Internal and external validation

- Patient-grouped outer CV assesses the whole development procedure; inner CV tunes model/features. All repeated visits/transplants of a recipient remain one partition. If kidneys from one donor create correlated outcomes, consider donor grouping or clustered sensitivity analysis too.
- Prefer independent center and/or later-calendar validation where feasible. Same-center random splits are internal validation, not external validation. A later visit of a training patient is not an independent patient holdout.
- Temporal validation must account for follow-up maturity, deidentified date handling and changing immunosuppression/assays. A model trained on old eras may need prospective recalibration.
- Bootstrap optimism correction is an alternative for small prespecified regression models; resample recipients and repeat the **entire** pipeline. Do not present a single lucky70:30 split as scientific validation.
- Leave-one-center-out estimates transportability only if enough centers/events and assay overlap; center-specific missingness must be assessed.

## Sources of leakage to prohibit

Post-landmark labs/biopsy/treatment, features used to define labels without proper timing, repeated samples across folds, global differential-expression selection, global imputation/scaling/PCA/batch correction, outcome-informed assay filtering, pooled genotyping/ancestry estimation from holdout without a stated transductive design, fitting calibration on test labels, meta-model training on in-sample base predictions, threshold tuning on holdout, future outcome completeness selection.

For dynamic landmarks, keep patient clustering and prediction-time eligibility; repeated predictions add observations but not independent event information. Prespecified landmark weighting and cluster-bootstrap CIs are needed.

## Sample size

A cohort of40 with3AR cases or29 with7AR cases cannot support unrestricted feature selection, deep architecture or reliable calibration. Calculate development sample size using planned parameter count, event prevalence/incidence, plausible model fit and shrinkage; calculate validation size for precision in calibration/intercept/slope/discrimination and clinically relevant risk regions. A generic10-events rule is inadequate. Report whether achieved size falls below targets; simplify or remain exploratory rather than invent precision.

Sources: [2025 primer](https://pmc.ncbi.nlm.nih.gov/articles/PMC12106283/), [external validation2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10788734/), [PROBAST+AI](https://doi.org/10.1136/bmj-2024-082505), [sklearn leakage](https://scikit-learn.org/stable/common_pitfalls.html).
