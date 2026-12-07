# Exploratory time-reconstruction probes — protocol before looking at outputs

29 November 2026. These are **nonclinical feasibility probes**, not a fitted or externally registered clinical prediction model. The available STAR part is an auxiliary malignancy follow-up file. No graft-function trajectory, complement activity or treatment effect can be inferred from form timestamps. No simulated clinical patients, synthetic outcomes, patient exports or linkage. Prior archive inventory/aggregate counts were known; masked-date results were not.

## Probe A — observed reporting clock, not physiology

Use only `TRR_ID_CODE` and `PX_STAT_DATE` from `KIDNEY_MALIG_FOLLOWUP_DATA.csv` in the previously audited input ZIP. Verify its SHA-256. Group within a literal nonmissing TRR key, parse dates in calendar days, sort and deduplicate same-day statuses. A TRR key is an episode/registration key, not a verified unique person. Output aggregates only. Do not interpret order in the source CSV as time.

Eligibility: at least six distinct dated observations, so that both tasks have three complete historical intervals. Each eligible key contributes exactly one target to each task, preventing long-followed keys from dominating the score.

1. **Mask the penultimate date**, keeping its true value only for scoring. Compare (a) last observed date +365 days, (b) last observed date +last observed interval, (c) last observed date +median of the last three observed intervals, and (d) midpoint of the previous and following date. Only (d) is a two-sided *retrospective smoother*; it has access to the future and must not be described as a forecast. The known existence of a missing visit is itself part of this artificial mask design.
2. **Hold out the final date** on the same eligible keys. Evaluate only (a)–(c). This asks when a form that is known to exist was recorded, not whether an individual will return, be alive or have a functioning graft. Censoring is not modeled.
3. Report eligible keys, parsed rows, duplicate same-key/date rows, mean and median absolute error in days and fraction within 30 days. The tolerance is a descriptive clock diagnostic, not a medical threshold. Keep the original probes even if none improves on the calendar-year baseline. No parameter selection on this file.

## Probe B — structural ambiguity, not patient simulation

Analyze an intentionally favorable *linear measurement thought experiment*, not a kinetic model: columns represent four conceptual scores C (classical), L (lectin), A (alternative-associated), T (terminal). Rows are `[1,1,0,0]` for shared C4 processing, `[1,1,1,0]` for a common/amplified readout and `[0,0,0,1]` for a terminal-specific assay. These numbers define a mathematical example; they are not biological effect estimates. Compare the rank and a C-vs-L null vector under one observation, repeated observations with uninformative identity dynamics, addition of a duplicate shared assay, and addition of an independent upstream contrast. Examine noise amplification for nearly shared rows. Do not equate an in-silico rank increase with biological assay specificity, and do not relabel total protein abundance as activation-specific measurement.

## Decision gate

A useful clock result justifies further longitudinal **data acquisition**, not disease reconstruction. A rank deficit under this favorable model is a reason to return an unresolved mechanism and seek independent assays. Neither probe supplies clinical performance or licenses a 'first' claim. Any separate public-assay check requires public provenance, suitable repeated specimen/recipient/time mapping and a separate prespecified analysis before looking at values. No outcome-model training or patient-level release is authorized by these probes.
