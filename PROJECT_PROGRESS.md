# Project progress

## Renal-4D Final v8.1 — public staging record

The [Final public bundle](07_Results/Renal4D_v8_1_Dec8/Final/) reproduces **14/15 locked gates: NO-GO - staging only**. Both UAE point-risk non-inferiority margins were met. The legacy high-risk Mondrian gate still fails at **2/122** cap-only lower bounds; the two corrected rank lanes do not set that gate. The [manuscript](08_Documentation/Manuscript_Renal4D_Final.md) and [public Overleaf ZIP](07_Results/Renal4D_v8_1_Dec8/Renal4D_Final_Overleaf_Public.zip) use the corrected tables and figures. The ZIP passed CRC and static TeX checks; no local TeX build was performed.

| Artifact | SHA-256 |
| --- | --- |
| v8.1 bundle | `329446174f4cec7741e33b5121d96374a9026d6c51c9fa8b12fd35c4c7376eb2` |
| Locked v8.1 protocol | `8f7b82bdeeb7722c5a02566ab911505744c3e0ab0ddb430dee8c9e3e3b2c0a89` |
| Final public receipt | `b0c953eb4185f9172838d1bbc1a796f740924d58d209acfc8a439c1798272679` |
| Staging manifest | `3d024d05164d2154506180ee4628f2f879adbf5bc484215f6f84ed85995dba99` |
| A4 Edge proof | `b2d25d74d0ffdcd3520fc5f4cc965498ff5ce6672c48fee33671ec3975e0c352` |
| Print verification receipt | `bde11ca176cca7e5ea88eb1c22bc869489fd8afdbcc0f22aee5febe9d36ba42d` |
| `V8_1_METRICS.tex` | `9e391cc17493cd1b8de9566f0fc37056359b6e4a960c7466b737affd19ec67f3` |
| Overleaf ZIP | `67078a8b43c925c0143a3b873ae5be69a2bc924fb3a4d8f81146b1951f877cc7` |

Frozen integrity remains **120/120**. The verified public proof has eight A4 pages and seven figures. Phase 2C and the historical receipt were not overwritten. The public F7 records synthetic tests only; the guarded registry run and its disposition are separate from the public bundle.

The private renderer now verifies a stable, readable A4 PDF before committing its output directory. The registered TabM path runs end to end in synthetic CPU preflight, including FP32 CIF accumulation under autocast. The aggregate-only `render-a100` command was exercised on Windows with a synthetic finalized receipt; no real CUDA, accelerator training, or Linux browser execution is claimed. The [runbook](06_Experiments/Unified/v7_a100/A100_RUNBOOK_v7.md) records the target-host checks and the aggregate-only reporting boundary. **[PENDING A100 EXECUTION]**

Final local verification: 131 Python files compiled; CPU smoke and the Phase-3 arithmetic probe passed. The full Torch suite finished with **435 passed, 6 skipped, 3 warnings** (the local scientific environment supplied SHAP, which was absent from the Torch interpreter). The full scientific suite finished with **384 passed, 57 skipped, 3 warnings**. The public replay exited 3 as expected for a measured gate failure; `stage-public`, `print`, and `verify-print` succeeded. Public replay peak RSS was 434,958,336 bytes. The public ZIP passed CRC and static checks; native A100 and an actual TeX compilation are not verified.

## Phase 2C — December 8 public staging checkpoint

**v8.1 public retrospective: 14/15 gates; NO-GO for promotion.** The UAE point-risk model met both paired non-inferiority margins. `G_UAE_MONDRIAN` still failed on 2/122 high-risk cap-only predictions, against the locked maximum of zero. The corrected pooled rank lane had mean width 18.200 months and no one-month or cap-only bands. The separate Mondrian rank lane had mean width 19.097 months, 143 one-month bands, and no cap-only bands. Neither rank lane sets that gate.

The [Phase 2C public bundle](07_Results/Renal4D_v8_1_Dec8/Phase2C) contains the unrounded JSON receipt, all seven public figures, the editable architecture, offline HTML, and the eight-page A4 Edge proof. Full bundle SHA-256: `fefea69c779058cbaf52dcf227393366f832923c54ca008c54603b08539a4bbc`. Receipt: `6513b0da8742c9084a0b7d582fb5a3c47bfc9e83b3976d63996e46ad7e74142c`. PDF: `b1fbe6cb98c524d1f00e4a7df930954ade6d4b11f272b3048d0ded56edcc352d`. The previous publication files were not overwritten. The historical v8 receipt remains `fc094af347098bdff5a930692ae198d2f4d2fa30edc5536f8dfc1a5106d8be29`; all 120 frozen-file checks pass. The [unified manuscript](08_Documentation/Manuscript_Renal4D_Final.md) reports public results and registry methods only.

**STAR: blocked at launch preflight; no archive opened.** Audit, fit, score, ancillary studies, counterfactual arms and private render have no real execution receipt. All five registry gates remain unmeasured. Synthetic worker checks are implementation evidence only, not a `G_MEMORY` pass. **[PENDING A100 EXECUTION]**

## Phase-2B checkpoint (6 December 2026)

Phase 2B completed the public retrospective v8.1 work and the private-worker *architecture*, but not a private STAR execution. The public bundle was re-rendered to a **single synchronized fingerprint** after the Phase-2A audited fixes, and the private launch remains blocked on host memory exactly as the guard requires.

**Public v8.1 (retrospective, re-run with the fixed balance variance pooling):** `14/15` locked gates pass -> **NO-GO - staging only**. GSE131179 AUROC/Brier/log all pass unrounded (0.972222 / 0.073532 / 0.251328 vs 0.9688 / 0.0791); GSE230858 0.797569 / 0.175454 / 0.535432; GSE275824 0.777778 / 0.157623 / 0.482264; UAE Brier non-inferiority passes (`[-0.003607, -0.000513]`, upper ≤ 0.002), UAE AUC passes; the **v8 Mondrian high-risk cap gate still fails** (2 of 122 high-risk rows collapse at L=60 where the locked rule requires 0). The exact-rank lower band, now fitted by a separate unexpanded proper `RateFit`, is reported as its own diagnostic: mean lower 39.95 months, mean width 19.05 months, **zero L=60 cap-only** rows (137 one-month L=59 rows). No threshold was moved; the historical receipt `fc094af3…` is untouched.

Single synchronized bundle across receipt, staging manifest, HTML and Edge PDF: `333a03dcd0586752e356c62b6d85455512d3c77e41eb386f6f183d9726b22212`. Published artifacts in [07_Results/Renal4D_v8_1_Dec8](07_Results/Renal4D_v8_1_Dec8) (22 files, copied byte-exact): receipt `511dae3f…`, 9-page A4 PDF `bac95d0b…`, 7 figures (F1-F7) with F7 worker isolation present in HTML/PDF.

**Private STAR:** not run. Live free physical memory was **1,044,944 KiB - 1,336,292 KiB** across the guard checks, far below the unchanged **2,228,224 KiB** floor, so no archive was opened and no fit was substituted. The single-coordinator worker architecture is implemented and tested: `06_Experiments/Unified/v7_a100/run_v8_workers.py` (stdlib preflight, per-stage floor/frozen/bundle re-check, one heavy child at a time, 250 ms polling, declared-hash verification), the thin `renal_worker.py`, and `05_Implementation/v8_renal/worker_contract.py` (typed `JobSpec`/`StageReceipt`, disk-backed `streaming_lock` proven byte-identical to `FoldLock.from_edges`, resume digests, lstat containment, `SequentialRunner`). The private aggregate renderer (`v7_sota/worker_support.py`, `render-private`) produces a verified A4 Edge PDF on a synthetic fixture; real private completion stays `[PENDING]` until the guard clears. **Five-seed A100 remains `[PENDING A100 EXECUTION]`.**

**Verification:** `verify_frozen()` = `68 + 52` = **120/120** before, between and after all work; venv side 186 passed / 11 skipped, torch side 152 passed / 1 skipped, `run_v7.py --mode smoke` passes (checkpoint replay true, gate finite differences ≈1e-11).

## Phase-3 checkpoint (5 December 2026)

The [Renal-4D specification](06_Experiments/Unified/V8_RENAL_SPEC.md), canonical `v7_sota` implementation and `v8_renal` lane/statistics contracts are in place. The public CPU benchmark completed on retry with five measured cohorts and three quarantined sources. **NO-GO: 12/15 gates passed.** GSE131179 missed its two exact locked point cutoffs; UAE Brier non-inferiority was not established. The initial download-blocked run and the completed retrospective receipt remain staged. No previous public artifact was overwritten or promoted under Phase 3.

Private launch was blocked before the archives were opened: the recheck reported **2,073,144 KiB** available against **2,228,224 KiB** required. No Phase-3 STAR audit, pilot, ablation, clock sensitivity or private publication was produced. The 1.5 GiB process guard remains locked and its real STAR gate is pending.

Executable fingerprint for the completed run: `a6a96da2dbaa0374d179d07f6af837f7d70dd0fdd031b94a414f741da4c1609a`. Protocol SHA-256: `c32f01f8275380262ea53cc231e75f388e8dfb193d4fda00a1cf87da47bcf627`. See the [runbook](06_Experiments/Unified/v7_a100/A100_RUNBOOK_v7.md) for host preflight, isolated private runs and standalone public verification. A100 remains pending; none of the public cohorts is a private STAR proxy or prospective validation.

**V4 publication (30 November 2026).** Survival independently reproduced all three files; four v4 bundles now have 12/12 byte matches. The complete 68-file inventory, 6,415-row supplement and v4 Markdown/LaTeX passed their checks. The manuscript connects endpoint completion, simplex geometry, Fisher-Hessian attribution and censored lower-time prediction without linking cohorts. All four original figures were inspected; the separate renal print rendering leaves the original certificate intact. The full driver logged **120 passed, 3 warnings** and at least **59/68 matches** before its memory guard stopped it (exit **91**). All 68 files have item-wise replay evidence across runs; a single successful driver exit is the remaining computational gate. Both release and manuscript checks passed again after the stop. [Verified results](06_Experiments/Unified/RESULTS.md) · [driver status, certificates and visual audit](00_Project_Management/Verification_Report.md) · [remaining tasks](10_Session_Continuity/Pending_Tasks.md). `[KIDPAN NOT SUPPLIED]`.

**30 November 2026 — v4 continuation.** See the [v4 project record](00_Project_Management/PROJECT_PROGRESS.md) and [current verification report](00_Project_Management/Verification_Report.md). The missing three-way thoracic replay succeeded; the 56 original result/figure files passed item-wise replay across runs and retain their path/hash digest. The preceding 53/56 record below is historical, not the current v3 gate.

**30 November 2026 — unified operator manuscript.** Executed four additive experiments and generated [Markdown](08_Documentation/Manuscript_Draft.md) and [LaTeX](08_Documentation/Manuscript_Draft.tex) with five propositions, ten JSON-backed tables, four vector/raster figures and 22 verified bibliography keys. The work separates fixed-anchor time consistency, coalition-consistent attribution width, survival monotonicity and sharp endpoint completion bounds; conformal coverage is a sampling guarantee, not an identified set. Results are mixed across cohorts: improvement in internal urine forecasts, no uniform microbiome TV improvement vs v2, no general group-ranking or hazard-model accuracy advantage, and a substantial thoracic tie/censor interval. **61 tests passed** (49 frozen plus 12 new). All 44 frozen artifacts and nine new ones replayed byte-for-byte. Host memory pressure interrupted the final three-file thoracic replay; its save and the separate manuscript check succeeded, but a 56/56 replay is not claimed. See [exact results](06_Experiments/Unified/RESULTS.md), [verification](00_Project_Management/Verification_Report.md) and [next data needed](10_Session_Continuity/Pending_Tasks.md).

**29 November 2026 — four additive experiment IDs and manuscript.** The archived [Markdown manuscript](08_Documentation/Manuscript_v2.md) and [LaTeX source](08_Documentation/Manuscript_v2.tex) use exact aggregate JSON numbers. [Follow-up results](06_Experiments/Unified/RESULTS.md): both clocks and five principal urine contrasts; exact-ID gut/oral numeric-day replication; paired GEO group summaries with permutation and scaler controls; header-verified TX+90 non-estimability. The original 32 artifacts and 12 new JSON/figure artifacts were independently regenerated in the pinned environment. The final 49-test suite includes 22 additive cases; the reviewed manuscript separates the rate-matched anchor effect from changing the interpolation path. No raw patient exports or new environment installations. See the [verification report](00_Project_Management/Verification_Report.md) and [remaining inputs](10_Session_Continuity/Pending_Tasks.md).

Earlier checkpoint: **2026-11-29 — unified architecture implemented and executed.** See [code](05_Implementation/README.md), [results](06_Experiments/Unified/RESULTS.md), [replay driver](06_Experiments/Unified/reproduce.py), [figures](07_Results/Figures/) and [scientific report](08_Documentation/Scientific_Report.md). Real participant-grouped models and cohort-isolated public benchmarks now exist; the absence of KIDPAN blocks only the renal-registry study, not these executed experiments.

| Deliverable | Current status |
|---|---|
| Spherical relaxation + CLR memory | All Yozgat slots, nested LOPO, both time conventions, matched arithmetic ablation, 10,000-resample intervals; supervised twelve-month group experiment blocked by missing labels |
| Nullspace-aware design | LP bounds, tree/forest intersections, nonlinear conditional certificates, expected-Brier/width/sign acquisition and real-data attribution stresses implemented |
| Thoracic clinical engine | Real creatinine benchmarks, competing-risk integration, OOF Platt/isotonic, AJ/tie sensitivity, real typing perturbation and prioritization complete as research stress tests |
| Public isolated benchmarks | UAE horizon explanations; both GEO expression panels; Zenodo metadata plus both ion-mode matrix headers inspected |
| Validation scope | Internal stress tests, not external renal calibration, biochemical validation or proof of universal SOTA |

**Replay status:** 27 pytest tests passed (three upstream plotting deprecation warnings). All ten experimental configurations and the extra combined figure were rerun: 32/32 JSON/SVG/PNG artifacts byte-identical. See [verification](00_Project_Management/Verification_Report.md).

## Historical timeline

Earlier temporal feasibility checkpoint: actual registry form-time, mathematical rank and public molecular time-series **feasibility experiments had run**. Main KIDPAN table still missing; no clinical risk model trained or externally validated. See [research decision](08_Documentation/Temporal_Reconstruction_and_Data_Sufficiency.md), [results and reproducible scripts](06_Experiments/Temporal_Feasibility/Feasibility_Results.md) and [temporal evidence log](09_References/Temporal_Research_Log.md). The public spectrum analysis covered 33 complete recipients, not a matched US complement cohort.

**Latest paired-cohort pass:** [12 additional paper records](01_Literature_Review/Paired_Cohort_Evidence.csv), [research decision](08_Documentation/Paired_Cohort_Research_Decision.md), [CTOT release/geography audit](03_Dataset_Research/ImmPort_Release_Audit.md), six public catalog snapshots and [tool/query log](09_References/Paired_Cohort_Search_Log.csv). CTOT-01 geography corrected; DR58 catalog filenames—not participant data—confirmed for SDY479/557. Next: actual local KIDPAN header plus authorized SDY479 manifest/dictionary review. No new model results.

The earlier **external research pass** added [24 DOI-checked evidence records](01_Literature_Review/New_Evidence_Register.csv), [a public accession and official forms audit](03_Dataset_Research/Public_Accession_Deep_Dive.md), [four commit-pinned GitHub source reviews](05_Implementation/GitHub_Reproducibility_Audit.md), a [query/failure log](09_References/Web_Discovery_Log.csv) and a [clinical synthesis](08_Documentation/Cross_Source_Research_Update.md). No new local patient table or run-ready clinical model was obtained.

| 29 November deliverable | Evidence / decision |
|---|---|
| Audit of supplied archive | [All physical tables and manifest-only entries](03_Dataset_Research/STAR_Part002_Inventory.csv); all 11 CSVs read in place; 4,882,988 kidney malignancy forms, not an inception cohort. [Schema, counts, conditional missingness and era audit](03_Dataset_Research/STAR_Part002_Audit.md). |
| Investigator's KIDPAN candidate features | [Nine blocks + all other positions](03_Dataset_Research/KIDPAN_Priority_Blocks.csv); 291 selected and 184 remaining out of 475 manifest columns. Names/roles cannot be verified without the absent header. |
| Research evidence | [Decision synthesis of all 40 prior bibliography entries](01_Literature_Review/Evidence_To_Experiments_2026-11-29.md), with ExoTRU denominator clarification; [13-work prior-art supplement](09_References/STAR_Prior_Art_2026-11-29.md). |
| Design recommendation | [When is the uEV assay worth measuring?](08_Documentation/Flagship_Research_Recommendation.md): same-patient clinical + whole-urine comparator, incremental calibrated value, separate biological verification and stopping rules. Proposal, not results. |

**Next:** obtain the local path to the missing main file or the ordered header alone plus release-matched dictionary. Audit identity, time, endpoints and overlap before training. No patient rows copied to this workspace, no external linkage, no model fits and no clinical performance metrics generated.

## Earlier foundation — status as of 14 November 2026

The remaining entries in this section describe the earlier checkpoint, before the user supplied the November 29 archive.

| Milestone | Current state | Actual evidence / remaining gate |
|---|---|---|
| 1. Inspection, tools and literature | Bounded research stage delivered | Initial empty-root audit; successful research routes; top4/matrix/synthesis/query/claim/source records; full binaries and selected enrichment pending |
| 2. Complement and multiomics biology | Evidence-map stage delivered | Nine biological reports,43-row qualified map and biological source register; active-route clinical validation absent |
| 3. US datasets/access | Feasibility stage delivered |16-row comparison, feature/access/provenance/missingness contract; no matched four-modality cohort or acquired participant files |
| 4. ML mathematics/architecture | Written specification |10 methodology documents plus diagrams; actual endpoint/data and design review required |
| 5. Calibration/XAI | Written specification |Final-function calibration, metrics, shared/unresolved attribution and orthogonal validation; no predictions/SHAP computed |
| 6. Implementation/reproducibility | Blueprint and retrieval provenance only |No runnable ML code/environment/model tests; acquisition/audit/design gates pending |
| 7. Scientific synthesis/roadmap/handoff | Research checkpoint delivered |README/reports/roadmap/continuity; structural verification reported separately |

## Important research findings

No verified patient-matched US four-modality resource; C3/C4d/C5b-9 route ambiguity; SHAP is noncausal; fixed33–50% risk/10–30% intervention assumptions unsupported. Proposed day90/next365-day horizon is a research candidate, not an approved clinical standard. See Evidence_Register.csv and Problem_Formulation.md.

## Completed artifacts

30-record literature matrix; top4 portfolio;40-entry bibliography;30-claim evidence register;21-source biological register (plus query/retrieval logs);43-row biomarker map;16-row dataset comparison; model/calibration/XAI specifications; planned experiment/test interfaces and source diagrams. Fresh final verification confirmed77files,exactmanifestcoverage,13validCSVs,40uniqueBibTeXkeys and0unresolvedlocalfilelinks. This does not verify clinical efficacy or a runnable model; seeVerification_Report.md.

## Blockers and explicitly incomplete work

- PDF/supplement/source-copy acquisition: permission-classifier blocks; zero PDFs saved. Links/original known filenames retained. The user subsequently approved exactly the two previously blocked copy/client-introspection calls; both exact retries were attempted on2026-11-14 and again blocked by the temporarily unavailable safety classifier. No broader approval or completed copy is implied.
- Actual participant data, dictionary, join cardinality, events/follow-up and empirical missingness: not acquired/audited.
- Access/budget/contact/security/IRB approval: no request submitted or fee paid. OneDrive suitability unresolved for controlled data.
- Some metadata fields/full author lists/online-versus-issue dates: enrichment pending; JHU identity subsequently enriched, while its OA XML retrieval failed.
- Exhaustive systematic review, complete supplement reading and subscription databases: not performed.
- Executable ML implementation, model tests, real-data experiments, diagrams rendered, external/silent prospective validation and clinical impact: not performed.

## Continuation update

NEXT_SESSION_PROMPT.md was revised on2026-11-14 for repeated new sessions. It now provides a reusable main prompt, a short launcher and a closing checkpoint prompt. It loads changing progress from the latest saved files rather than hardcoding the current stage. No new research data, source download or model result was produced by this update.

## Historical next action (14 November; see latest checkpoint above)

Resolve approved bounded OA download execution and obtain CTOT manifests/dictionaries. Then assess actual patient/time/outcome/modality structure and clinician/institutional gates before coding/training. Do not repeat finished broad searches or claim that separate cohorts are paired.


## Phase-2 implementation checkpoint (4 December 2026)

The approved Phase-2 work packages were implemented and verified in this session. Executable code lives only in `05_Implementation/v7_sota` and the two `06_Experiments/Unified/v7_a100` entry points; all tests and gates were run natively on this workstation. The exact record is in `06_Experiments/Unified/V7_SOTA_SPEC.md` §12 and the manuscript's evidence-status line. No new public evidence was promoted.

- **Public (retrospective) run:** a fresh staged public CPU pilot completed 9 measured and 3 quarantined cohorts. A strict full-precision verifier passed **22 of 36** registered promotion checks. It did not pass `GSE230858` calibration (Brier 0.2095 vs 0.1833), the pooled composition TV comparison against v6 on `Gut` and both Yozgat clocks, the 0.85 LOCO radius target, or the <120 s four-cohort wall-time target (observed 4.76 + 7.69 + 157.26 + 155.78 s). Promotion is therefore withheld; the previously promoted receipt remains the public record.
- **Private:** the admission-only pre-fit audit completed and is name-free. The strict private CPU pilot remains **incomplete**: four sequential attempts exposed and fixed three latent defects in the internal diagnostic path (observed-cause risk-row alignment, calibration-first interval ordering, recovery sentinel-lab guard), each now covered by a regression test, and the final relaunch was stopped by the workstation's low-memory guard. Nothing restricted has left the private work directory.
- **Verification (observed stdout):** scientific suite 289 passed / 22 skipped; Torch suite 97 passed; `--mode smoke` replay/zero-delta/FD ≤ 1.18e-11; diagnosis timing 4.63 s (counts) and 3.59 s (native); `120/120` frozen entries matched before, between and after every step.
- **Fingerprints:** the promoted public receipt carries `code_sha256` `ff4080a1dfc5395397ba66300a0db4aea2ec6814ba34a72e3aaf927d26ccf7ab` and `protocol_sha256` `555528ca221d3a4505c5ed4eaf24eda39d936655fbc3989d86c80e2354ae6948`. Today's tree hashes differ (`756badbb5e0e30f364cb91fff8743222648ef7cefc721a80e36a72b0553255e5` and `2bf1e717ac8812bfbddfbf9dc3469409abde19c7f47c1a2469f1116330cd05a8`); this is stated exactly rather than reconciled.
- **Pending:** the strict and clock-sensitivity private CPU legs, private publication, the five-seed A100 runs, and any LaTeX build (no LaTeX engine is installed on this workstation).
