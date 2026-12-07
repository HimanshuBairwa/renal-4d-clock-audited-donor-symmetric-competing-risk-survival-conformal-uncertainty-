# Manuscript evidence map — 29 November 2026

The manuscript concerns three questions, not a single cross-study latent phenotype: how much of a future composition is predictable from population shrinkage; whether changing correlated predictors or the attribution summary changes an explanation; and which outcomes can actually be defined at a prospective landmark. The result bundle is the numerical source. Use prior work as design context, not as a head-to-head benchmark.

| Claim | Source in `06_Experiments/Unified/results/` | Counterexample to preserve |
|---|---|---|
| Out-of-person urine forecast and matched anchor/path contrasts | `molecular_v2.json` and frozen `molecular.json`, `molecular_weeks.json` | Day 5 to 6 TV; phase-offset short/long choose the same rate; retrospective smoothing sees a future sample. |
| Replication of the forecasting procedure in other renal-transplant specimens | `zenodo_microbiome.json` | Separate site fits; no numeric Pre clock, no short-gap replication and no transferable urine weights. `zenodo_views.json` still has no validated longitudinal serum crosswalk. |
| Bounds and assay selection | `polytope.json`; clinical proxy analyses in `thoracic.json`, `thoracic_sensitivity.json` | Risk can be identified even when route contrast is not. Design prior and idealized assays are not calibrated tests in recipients. |
| Disagreement of explanations and sensitivity to scaling | `geo_v2.json` and original GEO JSONs | Magnitudes remove within-group cancellation, not small-rank quantization or instability. GSE142667 has no trustworthy person fold; SAGA emitted convergence warnings. |
| Clinical forecasts, calibration and competing events | `thoracic.json`, `thoracic_sensitivity.json`, `thoracic_tx90.json` | First-available +365 is not TX +90. Event-order sensitivity uses frozen predictions. Earlier landmark is unidentifiable; no renal clinical model. |
| Time-dependent model attributions | `uae.json` | Final marginal survival Shapley explains a monotonic projection, not native tree margins or causal effects. Native CKD, not renal allograft failure. |

Digest-qualified raw inputs stay outside the report. Only exact JSON numeric tokens enter result tables. Paired intervals condition on the fitted predictors; related horizons, sites, folds and ablations are not independent hypothesis tests.
