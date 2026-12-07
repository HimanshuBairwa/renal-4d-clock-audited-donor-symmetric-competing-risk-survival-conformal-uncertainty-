# Renal-4D Final — Phase 2A completion and Phase 2B handoff

**6 December 2026.** Public retrospective v8.1 staging is complete. **14 of 15 locked public gates pass; the promotion decision stays NO-GO** because the v8.1 UAE Mondrian high-risk cap-collapse gate fails under the unchanged threshold (2 of 122 high-risk rows collapse at L=60, where the locked rule requires 0). No threshold was moved after readout; no private STAR archive was opened; the historical frozen v8 receipt (`fc094af3…`) is untouched.

## What was implemented (every change landed test-first)

- `06_Experiments/Unified/v7_a100/protocol_v8_1.json` — `renal4d-v8.1-retrospective`, seed 1729, parent v8 protocol/code/receipt hashes recorded, frozen gates and margins restated **only as validation checks**; unknown cohort, recipe signature, recipe key, or a moved gate/margin fails closed.
- `run_v7.py --protocol {v8,v8.1}` — v8 default stays byte-compatible; v8.1 rejects every private/public-mixing argument; v8.1 receipts carry the complete `v8_1_bundle_fingerprint()` and fail the run if the bundle changes mid-run.
- `v7_sota/release.py` — `v8_1_bundle_fingerprint()` (all public modules + both protocols), `protocol_config()` fail-closed validator, v8.1 dispatch in `public_study`.
- `v7_sota/diagnosis.py` — `fit_balance_base` / `predict_balance` (positive-weight, exact scale invariance, explicit `insufficient_balance_support` fallback), `_lean3_temperature_proper` (proper-only gain weights and bounded temperature; only evaluation rows are scored), recipe dispatch with explicit fallback statuses.
- `v7_sota/survival.py` — `uae_clinical_design` (6→12), `fit_uae_event`, `uae_ht_brier` (row denominator), `uae_lower_rank` (exact finite split-rank; L=59 one-month bands counted separately from L=60 full support), quadrature-verified `continuous_payoff` / `continuous_aipc` diagnostics, `uae_risk_estimate` (frozen v8 lanes with only the event model swapped).
- `v7_sota/uci_controls.py` — canonical 26-token ARFF reader shared with the release audit, feature-group/label-set audit, evaluation-only 30% and 60% lab-masking stress.
- `06_Experiments/Unified/v7_a100/v8_publication_suite.py` — fail-closed `stage-public` (receipt bytes copied verbatim, gate rows recomputed from raw numbers), seven figures (SVG + 300-DPI PNG), Markdown/TeX/gates views, CSP-hardened standalone HTML with inlined SVGs, headless Edge A4 print + pypdf verification; `render-private` reserved for Phase 2B.
- `v7_publish.py --dec8-suite` — invokes the suite on a public receipt snapshot only.

## Red → green evidence

`05_Implementation/test_v8_1_renal.py`: 14 tests written before the implementation, observed failing on missing behavior, then green. Final shipped-state suites: venv side `test_v4/v5/v6/v7_nested/v8.1` = **170 passed, 11 skipped**; torch side `test_v8_renal/test_v7_sota/test_v7_nested/v8.1` = **134 passed, 1 skipped**; `run_v7.py --mode smoke` passes (CPU Torch, checkpoint replay true, gate-gradient finite differences ≈1e−11). `verify_frozen()` = 68 + 52 = **120/120** before, between, and after all work.

## Final public v8.1 result (retrospective, reused partitions, no new external validation)

| Cohort | v8.1 recipe | v8.1 metrics | frozen v8 | gates |
| --- | --- | --- | --- | --- |
| GSE131179 | `lean3_temp_fpkm` | AUROC 0.972222 / Brier 0.073532 / log 0.251328 | 0.968750 / 0.079111 / 0.264576 | 3/3 pass (both previously failed cells now pass) |
| GSE230858 | `bal8_mix20` | 0.796181 / 0.176739 / 0.537879 | 0.789236 / 0.182756 / 0.552645 | 3/3 pass |
| GSE275824 | `protected_native_array` | 0.777778 / 0.157623 / 0.482264 | identical | 3/3 pass |
| UAE | `clinical_hinge_RateFit` | IPCW AUC 0.910086 / HT Brier 0.049469; paired vs Ridge: Brier Δ −0.002031 [−0.003607, −0.000513], AUC Δ +0.007870 [−0.003295, +0.018281] | 0.903115 / 0.052295; Δ +0.000795 [−0.000925, +0.002567] | Brier non-inferiority **passes**; AUC passes; **Mondrian gate fails** (2/122 high-risk cap-only rows vs 0 required) |
| UCI_CKD | frozen replay + audit | ridge 0.9998 / boost 0.9999; canonical parity true | unchanged control | pass |

Frozen-integrity, quarantine, and timing gates pass. **Aggregate 14/15 → NO-GO.** The new exact-rank lower band (separate diagnostic lane: high-tier feasible coverage [0.9340, 0.9794], mean lower 41.2 months, zero L=60, but 180 of 485 overall one-month L=59 rows) is reported next to — never in place of — the failing v8 Mondrian rule.

## Promoted artifacts (public only)

`07_Results/Renal4D_v8_1_Dec8/` (22 files, copied byte-exact from the verified staging directory):

- `results_cpu_v8_kidney.json` — SHA-256 `b5371a7cf8b44f723a804e9ad3532a9b2ce866c15f7a0cb50e423d8312c96faa`; `status=completed`, `protocol=renal4d-v8.1-retrospective`, 14/15 gates, 145.5 s, 413.7 MiB peak.
- `Renal4D_Dec8_Staging.pdf` — 8 A4 pages, 231,208 bytes, SHA-256 `cb9c7b0d83f2d3917496bcf159a0e6fba73a182fe2ff896cb5ee62bbdac8db20`; every page text-verified (full-precision 0.972222, threshold 0.9688, margin +0.002, NO-GO) with no private tokens.
- `Renal4D_Dec8_Staging.html` — self-contained strict-CSP proof; `V8_1_METRICS.md/.tex`, `V8_1_GATES.md`; figures `F1_architecture`, `F2_molecular_points`, `F3_molecular_changes`, `F4_uae_forest`, `F5_uae_bands`, `F6_uci_audit`, `F7_worker_isolation` (SVG + 300-DPI PNG); `staging_manifest.json`, `print_verification.json`.

## Provenance hashes (record both)

- **Metric-run bundle** recorded inside the receipt: `73450392f1d53a93c91849304658c00c5baa3ee0c3b053051bbba0613537226b` — the exact code+protocol state that produced the 14/15 numbers (provenance-stable for the whole run; a read-only probe watched the bundle every second and logged zero drift).
- **Shipped renderer bundle** (identical metric code; F2 layout labels only): `ccd9beaf2fcf004c937cd138090e4d27b5a5c99ae5355bea38aa87e23965c54c`. The suite recomputes all metrics from the receipt's raw numbers, so this bundle produced the same table values, gates, and PDF content from the identical receipt bytes.
- Historical v8 staging receipt `fc094af3…` and protocol `c32f01f8…` remain untouched; `fingerprint()` of the legacy path changed only because the frozen-file set excludes `v7_sota` by design.

## Working state for Phase 2B tomorrow

- `verify_frozen()` = **120/120** at handoff.
- Live `GlobalMemoryStatusEx` free-physical snapshot taken during this phase: **1,112,708 KiB** at 06:36 local — far below the unchanged private launch floor (`2,228,224 KiB`); expect the admission-only audit to fail cleanly on RAM unless the host frees memory. Do not lower the guard.
- Phase 2B remains fully unauthorized-by-default: STAR admission under the unchanged floor/guard, subprocess-isolated workers (≤1,100 MiB acceptance target), strict fit/ablation/CNI/recovery/transfer lanes, private render, then a separately authorized five-seed A100 leg. Nothing of that was attempted tonight.
- Rollback: delete `07_Results/Renal4D_v8_1_Dec8/`, `08_Documentation/Renal4D_v8_1_Phase2A_Handoff.md`, `protocol_v8_1.json`, `v8_publication_suite.py`, `test_v8_1_renal.py`, and revert `release.py`/`diagnosis.py`/`survival.py`/`uci_controls.py`/`run_v7.py`/`v7_publish.py`; the frozen v1–v6 trees and historical receipt are untouched either way.

## Honest limitations carried into the manuscript

Retrospective reuse of the five historical outer partitions (development knew the old receipts); no new external cohort or forward period; no supervised artifact-selection guarantee after the same partitions were inspected; GSE131179 remains 34 allograft specimens (16 for-cause TCMR vs 18 surveillance); GSE230858 balance pairs are prediction-adaptive, not a biomarker panel; UAE/UCI are native-CKD controls, not transplant outcomes; the v8.1 UAE Mondrian rule still fails and the rank band's width cost is real. Any publication language must preserve these boundaries.

## Phase-2B update (6 December 2026)

The Phase-2B pass fixed the 8 audited Phase-2A defects test-first and re-ran the public bundle: the balance fit now threads the registered `variance_pooling` 0.5, the exact-rank band is a separate unexpanded `RateFit`, and every figure was re-inspected (F3 observed-delta dots + Bonferroni lane, F2 unclipped `GSE*` labels with sparse ticks, F4 dynamic limits, F5 consistent width annotations, F6 class-conditional rows, F7 in the HTML/PDF). Public result is **14/15, NO-GO - staging only**, with one synchronized bundle `333a03dc…` across receipt, manifest, HTML and 9-page Edge PDF in `07_Results/Renal4D_v8_1_Dec8`. The worker-isolation architecture (`run_v8_workers.py`, `renal_worker.py`, `v8_renal/worker_contract.py`, `v7_sota/worker_support.py`) is implemented and tested; the real STAR execution stays `[PENDING]` because live free memory (1.04-1.34 GiB) is below the unchanged 2,228,224 KiB floor. The historical receipt `fc094af3…` is untouched.
