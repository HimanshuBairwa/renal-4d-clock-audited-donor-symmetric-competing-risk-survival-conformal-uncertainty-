# Verification report

This report distinguishes reproducibility of code, calculations and files from clinical utility and biological validation.

## V4 release — four verified bundles and promoted manuscripts

| Gate | Direct evidence |
|---|---|
| Remaining experiment | `run.py --v4 conformal_survival_v4 save` and independently `check` both exited **0**, with the same JSON `791d77ee08566049bb3489117772c50e771ddbe2a6b4a88037c91f7cfec7b08a`, SVG `0d44582bef87680ee08fbbe8fc550f7fdabcd406c5884d18087ebe6d5411b803` and PNG `6c6dac0e2e73c96809071e67aa27b6cb3fc9c7c94eacd512d0768283664cdc35`. Four logistic convergence warnings in each standalone invocation reported the 500-iteration cap; no fit was retuned. |
| Release inventory | `release_v4.py save` and `check` matched all 68 manifest entries and the [6,415-row aggregate supplement](../06_Experiments/Unified/V4_TABLES.md). Digests below use sorted relative path, colon, content SHA-256 and LF. This gate alone is not a refit. |
| Promotion and lexical audit | `manuscript.py publish-v4` then `check` both exited **0** for **v4**: 13 tables, 4 figures, 14 citation keys, **1,116/1,116 audited numeric occurrences in each format**. The living [Markdown](../08_Documentation/Manuscript_Draft.md) and [LaTeX](../08_Documentation/Manuscript_Draft.tex) are v4. Neither frozen v3 backup was overwritten. No compiled TeX proof is claimed. |
| Visual inspection | Opened all four original v4 PNGs. The simplex, spectral and survival figures had readable titles, axes, units and intervals without visible clipping. In the survival panels some thoracic intervals fall inside their point markers; the supplement supplies exact limits. The renal manuscript figure uses a separate print copy: five readable ticks in panel B, 10.63 pt minimum clearance. The pixel change is confined to the tick-label band. Both original and both print figure bytes passed `publication_layout_v4.py check`. Print figures are not counted in the 68. |
| Unrestricted tests | The full driver's own log reported **120 passed, 3 warnings in 16.21 s**. This supersedes the earlier resource-stopped unit attempt. |
| End-to-end driver | **Exited 91 (host-memory guard), not 0.** The reporting connection timed out, but the original Windows process continued; its exit was observed directly. The last readable progress showed all 32 baseline + 12 v2 + 12 v3 files and the three renal v4 files had passed, then `Recomputing simplex_duality_v4`: **at least 59/68 were observed in this invocation**. The temporary log is no longer available; the exact stage at termination is not known. No final single-run certificate was observed. The guard stopped the job on its memory rule, not on an observed digest mismatch. No duplicate fit or automatic restart. |
| Post-stop verification | Standalone `release_v4.py check` and `manuscript.py check` both exited 0 again. **68/68 files have item-wise byte-replay evidence across completed checks**; the one-command end-to-end gate remains open. The project file register contains **254 unique paths, all present**. |

| SHA-256 certificate | Digest |
|---|---|
| Immutable 56 legacy experiment files | `3f65addcd84437541bf169e62898373d81e7065ad600d6e24307604b1aa4178b` |
| Four v4 experiments, 12 files | `83c487cf68a455b944333619fc687436fd7ffb3891d7888ff337d467ee037def` |
| [Complete 68-file path/hash manifest](../06_Experiments/Unified/V4_ARTIFACTS.sha256) | `5deecf2d9eadef54b26bdf80fd61f0c528e5ad8dbb9b010e7efbd14524e29412` |
| Aggregate supplement (separate from the 68) | `19dcaeb9858c4758942f48c1ee4c33b9e2e53e4cf7faf5f76fbf661e70703d2b` |
| Published v4 Markdown / LaTeX (separate from the 68) | `7a0f80f7d7d0356d8bff2251dc4760e0dcccfaed2f9a1f164ccbabf1d4c85f64` / `d517fc327c7f47511e669baccbe5a101886aef9e537800110edec0600a68606b` |

**Data boundary:** aggregate counts, errors, fold diagnostics, uncertainties and figures only; zero participant rows exported, no individual forecasts, fitted weights or cross-cohort linkage. A post-stop structural scan of the four v4 aggregates found no explicit participant identifier fields. The only arrays of objects were the spectral folds and their model-selection records; none were participant rows. The archived v3 Markdown and TeX rechecked against their frozen hashes. The external STAR archive remained read-only. Numeric reproducibility is not external clinical validation. `[KIDPAN NOT SUPPLIED]`.

## Earlier v4 checkpoint — manuscript source and three figures audited before survival was available

**30 November 2026.** Fresh on-disk SHA-256 checks matched the prior 56-file certificate `3f65addcd84437541bf169e62898373d81e7065ad600d6e24307604b1aa4178b` and the nine previously replayed v4 files `aac1802f037f6f973c041cd03781ce31a84e733626adda1039a83ae3940d19a2`. The inventory digest of these 65 files together is `bd0bb9f3c1a15afaccb1823635d3e23201a8abdc4b67d34e24789243a236b2d5`. Hashing existing files is not another refit or a 68-file driver receipt. No survival artifacts or release files were present.

| Gate | Evidence from this continuation |
|---|---|
| Survival `save` | Foreground preflight held **before launch**: 0.99 GiB physical / 4.92 GiB commit available, below the operator's 2 GiB physical start gate. No `save` or `check` receipt. |
| Unrestricted pytest | A separate run began at 0.90 GiB physical / 4.92 GiB commit. The memory guard stopped its own test process before pytest printed a summary; the wrapper exited 1. No fresh pass count. Last **completed** unrestricted run: 120 passed, 3 warnings. |
| Manuscript | Checked 23 numeric prose references against the three existing aggregate files and 14 citation keys against the bibliography. This is **not** the v4 two-format table audit. `manuscript.py check` exited 0 for **v3**, 10 tables, 4 figures, 22 citations, both formats. Both living files equaled their frozen v3 backups. |
| PNG inspection | Opened renal, simplex and spectral PNGs. Simplex and spectral labels and intervals were legible with no visible clipping. Renal panel B had a −3.77 pt tick-label gap (overlap). An independently regenerated [print PNG](../07_Results/Figures/Unified_renal_esrd_v4_print.png) and SVG use five labels with 10.63 pt minimum separation. The PNG difference is confined to box `(1652,775,2594,800)` on the 2640 × 1656 canvas. Inspected the print PNG; no marks or intervals moved. No fourth PNG exists to inspect. |
| Print verification | `publication_layout_v4.py save` and `check` exited 0 and checked the **original** renal figure pair before checking the print copies. Print SHA-256: PNG `6725bac1b630d270ae4b260bd12602896717e374cea53b1294f0da107791c2da`; SVG `213030a03591cbe48d69e8f701fade999a653cc27023b3592d61e4e97fdea98a`. Neither counts toward the 68 experimental artifacts. |

The [source](../08_Documentation/Manuscript_v4_Source.md.in) distinguishes exact ellipsoid width from finite-ensemble variation, endpoint completions from label prediction, and observable-time coverage from estimated-IPCW sensitivity. No synthetic survival result, participant row, prediction vector or cross-study linkage was produced. V4 release tables, promotion, v4 lexical audit and the end-to-end driver remain pending. `[KIDPAN NOT SUPPLIED]`.

## Previous v4 checkpoint — nine independent matches, release not certified

The pinned, single-thread `run.py --v4 rashomon_spectral_v4 check` exited **0**; the existing spectral JSON/SVG/PNG were independently reproduced without another save. Their three-file path/hash digest `891eed5889d69a97b4520bd9fadf0b3d3be15cc555836d58d5c29aef93a31672` is now replay-backed. Combined sorted path/hash digest for the **nine independently matched** renal, simplex and spectral files: `aac1802f037f6f973c041cd03781ce31a84e733626adda1039a83ae3940d19a2`.

The next stage started `conformal_survival_v4 save`; the host stopped the job under critical system memory pressure. There is no survival save receipt or saved JSON/SVG/PNG. No survival check, release command, manuscript promotion, four-PNG visual inspection or full 68-file driver ran in this attempt. This was not a reported numerical mismatch. [Resume at survival save](../10_Session_Continuity/Pending_Tasks.md). `[KIDPAN NOT SUPPLIED]`.

## Earlier v4 execution checkpoint — before the successful spectral replay

| Experiment | Aggregate JSON + SVG + PNG | Independent byte comparison |
|---|---|---|
| `renal_esrd_v4` | Saved | All 3 matched; command exited 0 |
| `simplex_duality_v4` | Saved | All 3 matched; command exited 0 |
| `rashomon_spectral_v4` | Saved; three-file save receipt present | No completed `check`: host stopped the job under critical system memory pressure |
| `conformal_survival_v4` | Not run in this sequence | Not run |

The first spectral save attempt correctly refused mismatched transcript axes. An identifier-only audit of the digest-checked RNA archive found 57 files, 60,448 required IDs in every file, 60,466 in the union, and no duplicates. The adapter now aligns the required panel by exact ID and rejects a missing or duplicate ID. Two regression tests failed before the fix; unrestricted pytest subsequently exited 0: **120 passed, 3 warnings**. Neither the locked protocol nor the model grid changed. The subsequent save succeeded. The interrupted replay is not evidence of a numerical mismatch; its saved file hashes are not an independent replay.

Sorted path/content SHA-256: 56 frozen artifacts `3f65addcd84437541bf169e62898373d81e7065ad600d6e24307604b1aa4178b`; six independently replayed renal and simplex files `7946018b35f6392547fcfb8d51f4acc2c6c55da3a3d04c8ad1a6d6d92192716e`; three spectral files **inventory only** `891eed5889d69a97b4520bd9fadf0b3d3be15cc555836d58d5c29aef93a31672`. Both living drafts still match the archived v3 bytes. No v4 promotion, lexical manuscript certification, four-figure visual sign-off or 68-file end-to-end replay is claimed. See [next command](../10_Session_Continuity/Pending_Tasks.md). `[KIDPAN NOT SUPPLIED]`.

## 30 November 2026 — v3 independent replay gate and v4 entry

`thoracic_conformal_manski check` returned zero in the pinned interpreter, not `save` mode. JSON `051f765a98881f3ad20d52026a6b73de44168eb591191cccccd59ec1cca4e306`; SVG `b457e07e6959f78a0f5e4cb4296ffc37a9d033d26c40ade13a3eb09478ba5e49`; PNG `9355c44f880452f51ab2a5f1c9160588a7e7f24bf4d754e9c04c653d693138a8`. The prior 53 and these three all replayed across the two runs. Baseline/v2/v3 inventory: 32/12/12; combined `3f65addcd84437541bf169e62898373d81e7065ad600d6e24307604b1aa4178b`. Frozen pytest: 61 passed, 3 SHAP/Matplotlib warnings. Root before editing: 73 passed, 33 missing-module failures in the partial v4 tests. The user accepted the frozen-suite gate and requested a green unrestricted suite for v4. V3 `manuscript.py check` matched both formats. Existing Markdown and LaTeX backups matched their sources by SHA-256 and were left in place.

## 30 November 2026 — v3 operator experiments and manuscript (historical interrupted run)

**Executed:** four new aggregate JSONs and four SVG/240-DPI PNG pairs. `pytest -q -p no:cacheprovider` on the pinned interpreter: **61 passed, three upstream SHAP/Matplotlib pending-deprecation warnings**. The 49 original test cases' ten source files still have path/hash digest `a42b261bdc3ba045adfc54898a07aec65f53e52aec0cd6ee7e176bdbd9a24b6a`. Used `-I -B`, one numerical thread, no installations, and sequential fits. CPython/scikit-learn/SHAP are the frozen runtime; the exact TV sweep uses Numba 0.67.0 with llvmlite 0.49.0 and no disk compilation cache. [Protocol](../06_Experiments/Unified/V3_PROTOCOL.md) · [results](../06_Experiments/Unified/RESULTS.md).

**Final replay status: 53/56 artifacts matched byte-for-byte; the full driver was interrupted, not certified.** The driver ran 61 tests successfully, replayed the 32/32 baseline and 12/12 v2 families, and completed `check` for `unified_semigroup_v3`, `geo_coalition_v3` and `uae_monotone_v2` (9/9 files). During `thoracic_conformal_manski check`, the host stopped the background job because system memory was critically low. The thoracic `save` had exited 0 and all three saved artifacts have hashes, but there was no completed independent byte comparison for those three. No numerical mismatch was reported and no automatic restart was attempted. The driver did not reach its final certificate or manuscript subprocess. The separately executed `manuscript.py check` did exit 0 for both formats. The following **inventory** hashes are not a substitute for the interrupted computation. Frozen baseline 32-file digest `581f4c0aeee116ab93f673f1ee9185358c7a67098fd95adef5497ae43d50da65`; frozen v2 12-file digest `175c188684620e9f3c21ffe12c6515dc86f309d6df3b2f111e1cde6241374d14`; new v3 12-file digest `c1dbac90f4311d2c9f1876c97c65829e94d0b204053d6166f905fe66b8a4f61c`. Canonical path/hash inventory over all 56 files: `3f65addcd84437541bf169e62898373d81e7065ad600d6e24307604b1aa4178b`.

**Scientific checks:** the inner spherical TV/H² sweep matched direct enumeration including simplex faces and duplicated fractions. The normalized half-power chord matched SLERP only after angular reparameterization; alpha = −1 gives mixture. The finite-sample conformal rank check enumerated all possible test ranks. A direct joint-mask computation agreed with restricting the full value table under shuffled partitions. Actual named/permuted atomic efficiency residuals were at most 6.661338148e−16 (GSE230858) and 1.33226763e−15 (GSE142667); the largest positive model-width certificate discrepancy was 2.775557562e−17. Refit v2 compositional losses, projected UAE scores/crossings and primary clinical Brier matched the frozen comparators within the stated numeric checks; this is distinct from the full artifact byte checks. Confirmed zero coupled crossings, nesting of all four censor budgets, sharp empirical endpoints from event counts, and patient-max order statistics in all six clinical interval arms. A finite-sample example and the actual zero-budget band demonstrate why a raw IPCW estimate must not be forced inside an identification interval. Estimates refer to their actual held-out populations, not a multi-organ combined cohort.

**Failure and resolution:** the initial thoracic fit reached rendering, where a LineCollection did not accept the `c` keyword. No partial artifact was persisted. Reproduced with an in-memory regression test, corrected only the interval plot's `colors` keyword, reran the test and the full thoracic save successfully. No clinical inclusion rule or score was changed to obtain a passing run.

**Publication audit:** both [Markdown](../08_Documentation/Manuscript_Draft.md) and [LaTeX](../08_Documentation/Manuscript_Draft.tex) matched the generator byte-for-byte: five propositions, ten tables, four figures, 22 BibTeX keys and six displayed equations. Both v2 draft files are archived at their original byte hashes. An independent lexical audit matched all 566 numeric tokens in the metric, count and interval columns of 73 table rows to numbers in the cited JSONs. This checks provenance and transcription, not the truth of the scientific assumptions. New methodological references were checked by DOI/title against Crossref (Amari, Lei et al., Barber et al., Gensheimer and Narasimhan, Manski) or by citation metadata at JMLR (Fisher et al.). TeX environments/braces and figure paths were checked; **PDF not compiled**, since no TeX toolchain is installed. Final inventory check: **214/214 unique manifest paths**, 20 valid CSVs, 18 JSONs, 19 SVGs and 19 PNGs, no broken local Markdown targets and no `.pyc` files. The 40-file executable/publication source fingerprint was `a7b0d4ca8264a217bd830c4cbb6ae22ba4d3695a0e4748fc1a5831df4a37582e` using the same sorted relative-path/content-hash convention: implementation and test Python files, Unified Python files, the frozen environment lock, molecular input probe, both manuscript templates and `References.bib`. This is a static provenance fingerprint, not a replay. Restricted STAR data stayed in place; aggregate metrics/completions only. **[KIDPAN NOT SUPPLIED]**.

## 29 November 2026 — additive v2 and manuscript

**Tests:** the pinned interpreter with `-I -B -m pytest -q -p no:cacheprovider` reported **49 passed, 3 warnings** after final review: 27 original tests plus 22 new cases. No old test was replaced. The warnings were SHAP/Matplotlib pending deprecations. New mathematical fixtures independently enumerate both excluded recipients, recompute the Hellinger objective by lag regime, perturb the outer person's values, and distinguish Euclidean from normalized-root anchors. Other fixtures exercise sample ID reordering, duplicate/missing days, mass and numeric checks, train-only scaling, cancellation, gated origins and exact JSON tokens. A toy landmark fixture does not constitute a fitted clinical experiment. The final review added regressions for explicit missing TX origins, observable counts when a model cannot be fit, estimable Brier loss in a one-class holdout, and the matched-rate anchor contrast in Table IV. Both frozen GEO signed-group permutation comparisons were recovered; 9 of 36 compositional reporting blocks had insufficient support and released no person-specific score.

**Final post-review numerical replay:** the sequential `reproduce.py` plus four additive `run.py NAME check` commands exited 0. The replay itself ran the final 49-test suite (3 upstream warnings). `06_Experiments/Unified/reproduce.py` regenerated all 10 original JSONs, the 10 experiment figure pairs and the combined figure pair, and matched **32/32 files byte-for-byte**. Original aggregate path/SHA-256 digest: `581f4c0aeee116ab93f673f1ee9185358c7a67098fd95adef5497ae43d50da65`. Separately executed `run.py NAME check` for `molecular_v2`, `zenodo_microbiome`, `geo_v2`, `thoracic_tx90`; **12/12** additional files matched on recomputation. New-only aggregate digest `175c188684620e9f3c21ffe12c6515dc86f309d6df3b2f111e1cde6241374d14`; all 44 named artifact files `64b30697e5562962509aab143a501e9b0b2aaa3b8da0e453a34a3d6b39d60f8b`. SHA-256 covers each sorted relative path plus its content digest, not the clinical validity of an endpoint. Single numerical thread throughout; no heavy fits in parallel; no environment changes.

**Sources and warnings:** exact HTTP ranges, local names, decompressed sizes, CRC32 and pinned SHA-256 were checked on all three microbiome members. All 228 gut / 246 oral IDs matched exactly. There were no duplicate valid recipient-days, negative/nonfinite abundances or zero-mass specimens in this release; all-zero taxa were retained. The custodied STAR file matched its original digest. TX+90 fetched only the relevant headers after digest verification; it is a reproducible **missing-input result**, not a clinical fit. No MAG payload or registry rows were exported. The GEO run emitted three SAGA convergence warnings. An explicit per-arm fit check found 3/5 capped unscaled fits, 0/5 standard and 0/5 robust; scaling results compare finite-budget, differently penalized fits. No such warning was suppressed in the experiment.

**Publication and file audit:** `manuscript.py check` reproduced both drafts: **10 tables, 5 embedded figures and 17 distinct BibTeX keys**. Table metrics retain exact lexical JSON numbers; the new bibliography entries' DOI, title, journal and issue year matched the local evidence registers. Four displayed TeX equations and balanced braces were checked. No local TeX engine or BibTeX was found; PDF compilation/layout remains unverified. **191 files / 191 distinct manifest entries**, 20 structurally valid CSVs, all 14 result JSONs parsed, all 15 SVGs parsed and all 15 PNGs verified, no broken local Markdown targets or project `.pyc` files. New plots were also inspected visually. [Archived v2 manuscript](../08_Documentation/Manuscript_v2.md) · [v2 LaTeX](../08_Documentation/Manuscript_v2.tex) · [results](../06_Experiments/Unified/RESULTS.md) · [pending data](../10_Session_Continuity/Pending_Tasks.md).

## 29 November 2026 — unified codebase, clinical stress test and full independent replay

Executed `06_Experiments/Unified/reproduce.py` in the recorded CPython 3.11.3 / NumPy 2.4.6 / SciPy 1.17.1 / scikit-learn 1.9.1 / SHAP 0.51.0 environment, with one numerical thread per subprocess. **Exit 0: 27 passed, 3 warnings** (upstream SHAP plotting calls pending deprecation in Matplotlib; not suppressed). Fresh processing/fitting recomputed `molecular`, `molecular_weeks`, `polytope`, `thoracic`, `thoracic_sensitivity`, `uae`, `geo230858`, `geo142667`, `zenodo`, `zenodo_views`, then the additional forecast-contrast figure. **All 32/32 new output files matched byte-for-byte: 10 JSON, 11 SVG and 11 PNG**, including every stored metric, paired interval and plotted result. Canonical path + SHA-256 aggregate: `581f4c0aeee116ab93f673f1ee9185358c7a67098fd95adef5497ae43d50da65`. This is a rerun against the same inputs, splits, definitions, fonts and pinned environment, not an external-cohort replication.

Tests cover disjoint recipients (not just TRRs), future-form exclusion, future-query sentinel invariance, nested LOPO anchor isolation against explicit two-person exclusion, sphere/CLR boundary cases, partial person-time, competing CIF conservation, same-day competing events and Aalen–Johansen, horizon censor weights, OOF calibration input guards, LP/strict-leaf/nonlinear bounds, assay utility, exact survival Shapley additivity, and safe source parsing. Analytical fixtures test code; no fabricated clinical outcomes were used to train benchmarks.

Input provenance was checked in memory. The thoracic archive SHA remained fixed; public Yozgat and UAE workbooks matched their pinned digests; both GEO measurement payloads were matched to sample metadata; selected Zenodo members were range-checked and CRC/SHA verified without fetching the unrelated genomic payload. No individual registry records, predictions or trained weights were saved. An initial clinical run timed out; profiling identified slow string-array membership in grouped splitting. Sorted integer group codes preserved person separation and allowed full replays to finish. A leading empty formatted spreadsheet row initially broke a schema read; the parser correction has a regression test. No final benchmark failed.

Final workspace audit: **167 files / 167 unique manifest entries**, 20 structurally valid CSVs, no unresolved local Markdown targets. All 11 new PNGs decoded, all 11 SVGs parsed, all 10 aggregate JSON files parsed without nonfinite constants, and the 32-file digest matched the replay. No raw participant archive/workbook, individual prediction table, bytecode cache or learned-weight file was added. The output hash covers the new result and figure bytes, not the historical documents or all possible software environments.

[Full results](../06_Experiments/Unified/RESULTS.md) · [replay code](../06_Experiments/Unified/reproduce.py). Limits: no twelve-month Yozgat subject-label key; no verified 53-person GEO RNA crosswalk; undated HLA initial availability is conditional; no verified Zenodo serum person-time crosswalk; KIDPAN absent. Exact LP optimization of an arbitrary nonlinear black box is not claimed.

## 29 November 2026 — executed temporal feasibility experiments

- Fresh isolated Python re-read of all 4,882,988 STAR rows reproduced the saved SHA, 350,130 eligible keys, duplicate-date count and every stored clock score exactly. Arithmetic, chronological-input and exact-rank checks passed.
- The pinned 15,263,232-byte public Figshare workbook reproduced the entire primary assay audit and all seven reconstruction/forecast score rows. A fresh secondary run reproduced all stored TV/Hellinger values, wrong-person comparisons and 10,000-resample exploratory intervals exactly. No clinical target was used. The public raw workbook was not stored in the project.
- The SVG rendered in memory at 980 × 440 with no off-page text bounds; marker centers and endpoints agreed with the stored paired mean differences and intervals. This is an aggregate error plot, not anatomical imaging.
- Filesystem check: **112 files /112 unique manifest paths**, 20 consistently parsed CSVs, zero broken local Markdown file links, and no raw ZIP, XLSX, FASTQ, BAM or bytecode cache inside the project. The three Python scripts are now real feasibility-analysis code; the older zero-Python checkpoints below are historical. No clinical prediction model, external patient validation or state-of-the-art comparison was produced.

## 29 November 2026 — paired-cohort and rendered-release pass

Fresh verification found **99 files / 99 unique manifest paths**, 20 strictly parsed CSVs and zero broken local Markdown file links. The latest evidence register contains 12 unique DOI/PMID pairs not duplicated by DOI in the original bibliography or either prior supplement; 34 unique discovery/retrieval/tool records were checked. Six saved public browser snapshots contain the observed DR58 root, StudyFiles and ResultFiles listings for SDY479/557. The closure check matched the displayed package sizes, manifest names, dictionary and annotated-CRF names, all 34 and 44 StudyFiles rows, and the HLA_result directory listings; it found no signed-credential patterns. The geographic correction and staged-test arithmetic were also checked. No participant ZIP, clinical linkage, model run or validation resulted.

## 29 November 2026 — subsequent web, literature and GitHub research pass

Fresh structural audit: **89 files / 89 unique manifest paths**, 18 strictly parsed CSVs, no missing local Markdown link targets. The new literature supplement contains 24 distinct PMID/DOI pairs, none duplicating a DOI in the original bibliography or earlier 13-record supplement. All 24 were checked against Crossref: 23 matched exactly after title normalization; M17 used different antibody-mediated punctuation and matched the same DOI/work. A separate ESOT consensus was read for context. The query/status register has **41 unique records**, including failed routes and bounded negative searches.

Four distinct 40-character Git commit pins have source-file permalinks. This was static inspection, not reproduction of a model. Official annotation counts reconcile for the two cell-free RNA series (228 + 207 = 435 sample columns), labeled urinary-cell series (22 + 8 + 27 = 57) and Korean uEV-miRNA discovery series (40 + 29 + 20 + 19 = 108). Three PRIDE project/file inventories and separate OIRA kidney form IDs were checked. No project ZIP, spectrum, alignment, FASTQ or PDF artifact was created. No clinical model fit or treatment recommendation followed.

## Initial and pre-closure checks

Initial filesystem inventory: root existed with **0 entries**; no prior work overwritten or deleted.

Fresh pre-closure Python audit through context-mode:

- **75 files** present before adding this report and the file manifest.
- **12 CSVs** parsed strictly; all rows matched their header width.
- Literature matrix30rows/24columns; evidence register30/10; biological register38/22; complement map43/17; dataset comparison16/18; feature availability19/9; source provenance20/7; DOI register42/5; source URLs54/5; search log49/9; download register11/8; initial inventory1/5.
- Bibliography: **40 entries/40 unique keys**, balanced brace count, **no duplicate normalized DOIs**. This is a basic structural check, not a complete BibTeX parser/CSL rendering.
- Biological source IDs:21knownsource records;14distinctBIOreferences found in the mapping;**0unresolvedmapping references**.
- Markdown local file links:0missingexcept the two plannedclosurefiles (manifest andthisreport).
- Local PDFs: **0**. Python source files: **0**. No model test suite exists;no model tests run.

An earlier audit found one short Evidence_Register row(E25). The missing evidence-type field was added;the freshpre-closure auditabove thenreported0CSVwidtherrors.

## 29 November 2026 — archive/evidence supplement verification

- Immutable ZIP SHA-256 matched at intake and after analysis. All 11 physical CSVs were streamed to EOF in the primary audit; the 10 data payloads matched converter row/column counts and had no irregular-width records. The closure check independently compared every one of the 34 converter entries and every physical member with the saved inventory. KIDPAN is manifest-only, not locally parsed.
- Full kidney ancillary scan: 4,882,988 rows, 131 columns; raw malignancy code totals accounted for every row and completeness bands for all 131 columns. Episode/form key counts are not counts of unique recipients or graft failures. No participant example or individual date was saved.
- One-based candidate ranges expand to 59,18,27,92,24,18,19,33,1 positions; no overlaps. All 291 selected and 184 other positions partition 1–475 exactly once. This verifies numbering, not the absent header semantics.
- All 13 distinct supplemental PMIDs occur in the prior-art report. Source ledger coverage was checked for the original four priority papers, the 26 other matrix records, nine nonduplicated biological records and the CTOT landmark. Read depth and failed retrievals are reported separately; no new full systematic review claim.
- Workspace now has **84 files / 84 manifest entries**, **16 CSV files** with consistent widths, and **zero broken local Markdown file links**. The inputs have not been copied into the output root. No model training, clinical evaluation, external linkage or clinical data release was performed.

## Final closure verification — 14 November 2026 (historical)

Fresh final closure audit completed through context-mode:

- **77 files /77 manifest rows**, with exact set equality and no duplicate paths.
- **13 CSV files** parsed strictly with no inconsistent row widths.
- **40 bibliography entries /39 DOIs**, unique keys, balanced brace count and no duplicate normalized DOIs.
- **21 biological source records**,14 distinct mapping references and no unresolved BIO IDs.
- All local Markdown file links resolved; no planned-file exceptions remained.
- **0 PDFs and0 Python source files**; no model implementation or tests are implied.
- Audit output: `ERRORS []` and `RESULT PASS artifact structure and coverage`.

This is a structural/provenance check, not full bibliographic formatting, exhaustive source verification or clinical/model validation. The manifest tracks file paths/origin/date, not immutable content hashes for authored documents.

## Scientific/source checks actually performed

Top4DOI/title/author/dateidentitychecked againstCrossref andPubMed/EuropePMC;importantdenominator/method/numericalclaimsextractedfromoriginalabstracts/selectedfulltexts. OriginalSRTR/ImmPort/NCBI/BioStudies/ClinicalTrials.govmetadatausedfordatasetclaims. Source-specificcounts/dates/accessdepthretained. Biologicalworkstreamfileswereindependentlyfoundinthefilesystem andtheirCSVstructures/referenceschecked.

These checks do not independently replicate published experiments or comprehensivelyreadallsupplements. Bibliographyabbreviations/issueyeargaps andboundedreviewcoverage areexplicit. Metadata_Conflicts.mdquarantinesunverifiedcitations andinterpretationerrors.

## Not verified/not performed

PDF/supplementdownloads;actualclinicaldatasetcolumns/missingness/overlap;controlledaccess/IRB/storageeligibility;projectcode/tests/modeltraining;rendereddiagrams;realpredictions/SHAP;external/prospective/clinicalvalidation;all URLslive-recheckedatclosure;exhaustivesystematicreview.

## Execution restrictions

Permission-classifierblocks affectedclientintrospection,sourcecopy andsomeMCPcalls. No deniedcommandwasbypassed,configurationchanged,fee paidorrequest/contact submitted. Lawfulsource links/pendingdownloadstatearepreserved. The completedworkisaresearchfoundation andspecification,notanend-to-endclinicallyvalidatedimplementation.
