# Probe C: a real, masked urine-assay trajectory

29 November 2026. Exploratory methods supplement to the clock/observability protocol. This specification is written **after** verifying the public workbook's license, checksum, dimensions, sheet structure, anonymous header patterns and cell types, but **before computing or inspecting any reconstruction scores**. It is a local analysis lock, not prospective clinical preregistration. No graft outcome or clinical classification will be used. This non-US methods comparison does not change the initial US clinical-cohort preference.

**Source:** Yozgat and colleagues, *Longitudinal non-targeted metabolomic profiling of urine samples for monitoring of kidney transplantation patients*, [paper](https://doi.org/10.1080/0886022X.2023.2300736), [supplement v1](https://doi.org/10.6084/m9.figshare.24988658.v1), Figshare article 24988658/file 44012900, **CC BY 4.0**, SHA-256 `61fb33da960530160599aa298ac02761e73d99baa72e11805bd11009a74703f1`. Read in memory; no upload, row-level output, patient names or clinic linkage. `Sheet1` has anonymous patient/time-coded columns and m/z-like feature rows. No assumption about protein identities, EV compartment or outcome labels from this matrix.

## Selection and outcome

Use only headers matching `Patient_<id>_<day>D_1W` (case-insensitive) for this experiment. Other weeks/months are excluded; no conversion of ambiguous labels to actual dates. From time labels, enumerate ordered triples of distinct first-week nominal study days. Choose the triple shared by the largest number of distinct participant keys, then the widest span, then lexicographically earliest. **Do not inspect intensities to choose the triple.** Require at least 10 complete participant keys. Repeated same-label profiles, if present, are averaged per person/day after specimen normalization; never count replicates as people.

For all retained person-days use the reported numeric MS features, embedding each specimen as an array divided by its own sum. Zero is a reported numerical value, not an inferred biological absence. Require complete finite nonnegative measurements and positive total intensity for the primary selected columns; if those requirements fail, stop the primary score rather than changing the transform after seeing results. Do not map these features to named complement proteins. This relative-profile transform compares composition, not absolute concentration, excretion rate, true metabolite amounts, or graft function.

Loss: total variation distance `0.5 * sum(abs(predicted_fraction - observed_fraction))` on the same features, bounded in [0,1]. Normalize predicted profiles back to a nonnegative simplex where required. Average or take the median across one loss per person, not across features as independent observations.

## Fixed comparisons; no tuning

Let h1<h2<h3 be the selected nominal days. For **middle-day reconstruction**, predict h2 using:

- **Population-day reference:** mean observed h2 profile from all other eligible people. This uses other patients' reference visits, not the target person's future, and is a same-cohort leave-one-person-out comparator—not external validation.
- **Carry forward:** the target person's h1 profile only.
- **Canonical shift:** carry forward the target person's h1, add the mean h1→h2 change in all other eligible people; clip negative mass and renormalize. This is an intentionally simple version of 'canonical trajectory + individual deviation', not a causal counterfactual or a neural deformation field.
- **Two-sided interpolation:** blend the target person's h1 and h3 profiles in proportion to nominal day spacing. Label explicitly as *retrospective only*.

For **last-day forecasting**, predict h3 using h2 carry-forward, the leave-one-person-out h3 mean and the canonical h2→h3 shift. No h3 measurements of the target can enter a forecast. Comparators are fixed before evaluation. Do not pick the best horizon, feature or task afterward.

Report both tasks, mean and median loss, the paired mean loss change relative to carry-forward, wins/ties/losses versus carry-forward, eligible denominator, and excluded sample/time patterns. Centers, exact clock times, labels for rejection/graft failure and cross-center batch validation are not confirmed from this workbook. Cross-fitted reference curves share most participants across folds; descriptive cohort differences do not establish superiority in a new population. No tuning and no clinical risk estimates. Attribute the original data and identify all transformations and the exploratory nature of the analysis.
