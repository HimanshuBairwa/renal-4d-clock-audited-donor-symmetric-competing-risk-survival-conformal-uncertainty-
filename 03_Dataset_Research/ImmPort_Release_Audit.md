# ImmPort CTOT release audit: what is listed, what is paired, what needs permission

**29 November 2026. Scope:** official public catalog evidence, not a download of participant-level data. An isolated Playwright browser rendered the JavaScript catalog without logging in. Only directory links were opened. Six local snapshots below preserve the listings; no download, cart, sign-in, registration, linkage or acceptance of terms was initiated.

## Which cohort should we pursue first?

**For a US urine-modality methods study, request the CTOT-04 (SDY479) dictionary and manifest first.** It has a verifiable US parent registry, publicly visible urine mRNA and biopsy filenames, annotated case-report forms, and a directly associated publication that combined mRNA and metabolites. Those facts make a targeted feasibility request possible. They do **not** establish that the deposit contains the complete two-assay matrix from the paper, permission to use it, an eligible endpoint for future dysfunction or any of the three intended molecular blocks in the same people.

| Study | Cohort and geography | Public release evidence today | Unresolved |
|---|---|---|---|
| **CTOT-04 / SDY479** | [NCT00337220](https://clinicaltrials.gov/study/NCT00337220): 492 actual, US. Repository summary 494; clinical parent paper 485; metabolite substudy 241. These are not competing estimates of one analysis denominator. | [Download listing](https://www.immport.org/shared/study/SDY479/download): **`SDY479_DR58_ALL_DATA.zip`, 20.28 MB**. `StudyFiles` lists 34 files, `Protocols` 1, `ResultFiles` 2. DR58 tabular ZIP 2.35 MB, MySQL ZIP 2.71 MB, manifest 7.18 KB, table count 2.13 KB and subject-to-HLA result 379.94 KB. | No manifest contents, dictionary columns, row counts, keys, follow-up completeness or genotype/miRNA/protein panel audited. HLA result ≠ complement genotype. |
| **CTOT-01 / SDY557** | [NCT00308802](https://clinicaltrials.gov/study/NCT00308802): **280 actual, nine listed sites across US and Canada**. Completed July 2011. The [184-person 5-year follow-up](https://clinicaltrials.gov/study/NCT01974999) is a separate retrospective follow-up of this parent. | [Download listing](https://www.immport.org/shared/study/SDY557/download): **`SDY557_DR58_ALL_DATA.zip`, 15.59 MB**. `StudyFiles` lists 44 files, `Protocols` 4, `ResultFiles` 2. DR58 tabular ZIP 2.59 MB, MySQL ZIP 2.97 MB, manifest 9.52 KB, table count 2.14 KB and subject-to-HLA result 229.17 KB. | The study is **not US-only**. Confirm authorized site attribution, usable US sample/event count and missingness before using as a US development cohort. |
| **CTOT-08 / SDY1402** | [NCT01289717](https://clinicaltrials.gov/study/NCT01289717): official ID `DAIT CTOT-08`, **307 actual, US**, completed. Do not equate to [NCT01531257](https://clinicaltrials.gov/study/NCT01531257), Northwestern observational study with 1,000 *estimated* enrollment. | [DataCite](https://api.datacite.org/dois/10.21430/M3Z4SLIS4Q) confirms official [study](https://www.immport.org/shared/study/SDY1402) and relations to blood GEP work. A peer-reviewed CTOT-08–SRTR linkage now exists. | The browser operation for this download page was classifier-blocked; **no SDY1402 release ZIP name, size or file list is asserted**. No linked SRTR table acquired; published pairing does not grant access. |

All seven checked trial records (three CTOT parents, CTOT-01 follow-up, MKBS, VIRTUUS and BIOMARGIN) had **`hasResults=false`** in ClinicalTrials.gov at this check. This means no results section in those registrations, **not** no publications, no data or no study activity. Registry counts are current metadata, not publication analysis denominators. [Public registration API example](https://clinicaltrials.gov/api/v2/studies/NCT01289717).

### CTOT-04: the actual names that make a focused request possible

The [public StudyFiles listing](https://www.immport.org/shared/study/SDY479/download/StudyFiles?page=1) showed all 34 of 34 items. It lists:

- `CTOT04_DataDictionaryReport.pdf` (6.73 MB), `CTOT04_DataDictionaryReport_Instructions.pdf` (220.37 KB), `CTOT04_annotated_CRF_05NOV2010.pdf` (2.47 MB), `CTOT04_APPENDIX.pdf` and `SDY479_Data_Curation_Notes.doc`.
- `urinemrna_ref_ctot04.txt` (651.82 KB), `biop_ref_ctot04.txt` (26.93 KB), `rejn_ref_ctot04.txt`, `graf_ref_ctot04.txt`, `tran_ref_ctot04.txt`, `deth_ref_ctot04.txt` and visit/specimen-related candidate filenames. These names do not verify outcome definitions, patient keys, event counts or concordance between files.
- The only folder shown at the **ResultFiles** level was `HLA_result (2 files)`. Do not infer that these are metabolomics files. Some data can reside under StudyFiles or the structured packages; absence of an obvious metabolite filename there does not prove metabolites are unavailable everywhere.

The [DataCite DOI](https://api.datacite.org/dois/10.21430/M3YP3ROBVT) explicitly relates SDY479 to PMIDs **23822777** (urinary-cell mRNA) and **26047788** (metabolites + urinary-cell mRNA). This is bibliographic linkage, not an assertion that every column of either paper is included in the publicly visible download package.

Local evidence: [root catalog](ImmPort_SDY479_public_download.yml) · [StudyFiles catalog](ImmPort_SDY479_public_studyfiles.yml) · [ResultFiles catalog](ImmPort_SDY479_public_results.yml).

### CTOT-01: assays and definitions need to be read together

The [public StudyFiles listing](https://www.immport.org/shared/study/SDY557/download/StudyFiles?page=1) showed all 44 of 44 items. It lists:

- `CTOT01_DataDictionaryReport.pdf`, `CTOT01_DataDictionaryReport_Instructions.pdf`, `CTOT01_annotated_CRF_10NOV2011.pdf`, `CTOT01_APPENDIX.pdf`, `SDY557_Data_Curation_Notes.doc`.
- `adurnm3_ref_ctot01.txt` and `printSpecs_CTOT01_ADURNM3_R.PDF`; `aduchm3_ref_ctot01.txt` and `printSpecs_CTOT01_ADUCHM3_R.PDF`; `adhla3_ref_ctot01.txt` and its print specification; additional histology/ELIS-related filenames. Pair the filenames with the official specification/dictionary rather than guessing an analyte panel from abbreviated names.
- `biop_ref_ctot01.txt`, `rejc_ref_ctot01.txt`, `spec_ref_ctot01.txt`, `grft_ref_ctot01.txt`, `deth_ref_ctot01.txt`, `tran_ref_ctot01.txt`, and visit-related files. Small file size is not an observed outcome count.
- As in SDY479, the `ResultFiles` directory shows `HLA_result (2 files)`, which does not establish complement-SNP availability. The [DataCite record](https://api.datacite.org/dois/10.21430/M3OPJVGUBK) links the study to [Hricik et al.](https://doi.org/10.1111/ajt.12426) and other papers. Even a multi-center validation paper does not establish that its entire training and validation pipeline is reproducible from these files.

Local evidence: [root catalog](ImmPort_SDY557_public_download.yml) · [StudyFiles catalog](ImmPort_SDY557_public_studyfiles.yml) · [ResultFiles catalog](ImmPort_SDY557_public_results.yml).

### Access boundary and order of operations

1. The [official ImmPort download guide](https://docs.immport.org/download/guide/) and [download options](https://docs.immport.org/download/options/) explicitly say that downloading requires registered access. The public app can list filenames without providing anonymous permission for the contents. The DataCite records specify the ImmPort user agreement. No fresh sign-in or user-agreement acceptance was authorized or attempted.
2. With approved access/security, start with the **manifest, table counts, curation notes, dictionary and annotated CRF**, not the full cohort. The official [OpenAPI schema](https://www.immport.org/data/query/v3/api-docs) documents `GET /api/study/manifest/{studyAccession}`. Only the public schema was inspected, not the authenticated endpoint. Do not put credentials in chat or use someone else's repository links to bypass terms.
3. From the actual definitions, map recipient, transplant, visit, specimen, processing batch, assay result and biopsy date. Mark protocol versus for-cause visits. Reconcile a pairing table *before* counting complete assay blocks. Distinguish a prebiopsy collection from results available before a decision. Flag delayed results, missing reference examinations, retransplants, overlapping samples, and unmatched episodes.
4. Freeze a release and site population. Check the actual US-only subset if required. Restrict any secondary access to consented questions and institutionally approved storage. **The user's OneDrive project is not assumed approved for controlled rows.** Public catalog snapshots are preserved; no patient files are in these snapshots.
5. If a publication-specific assay is missing from the permitted release, record it as missing and prepare an approved collaboration inquiry. Do not impute the entire assay from another cohort or person, and do not assume another investigator's SRTR linkage permission transfers.

### Other compared leads and tools

- [VIRTUUS NCT03719339](https://clinicaltrials.gov/study/NCT03719339): 445 actual, completed, 13 listed locations in US/Canada; urinary-cell mRNA endpoints. The 204-person interim methods paper is not a report of final performance in all 445.
- [BIOMARGIN NCT02832661](https://clinicaltrials.gov/study/NCT02832661): 500 *estimated*, status `UNKNOWN`, listed sites in Belgium, France and Germany. European [GSE179772](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE179772) lists 88 **renal-biopsy** samples; [GSE175718](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE175718) lists 384 **blood** samples, each with its own associated paper. Consortium/author matches cannot turn these two deposits into Tinel's six matched omics views or a joint US urine dataset.
- GitHub: ImmPortDB publishes an [MIT-licensed MCP implementation, pinned at 65035b2](https://github.com/ImmPortDB/immport-mcp/tree/65035b2c8bb134a1e0850b46b30cd0869ab43112) and [skills sources at 64335f4](https://github.com/ImmPortDB/immport-skills/tree/64335f47f8a7ac3bae4c6154df809496c40410c5). We inspected the [table-count helper](https://github.com/ImmPortDB/immport-mcp/blob/65035b2c8bb134a1e0850b46b30cd0869ab43112/immport_mcp/tools/study_data.py#L59) and [study-availability function](https://github.com/ImmPortDB/immport-mcp/blob/65035b2c8bb134a1e0850b46b30cd0869ab43112/immport_mcp/tools/study_data.py#L186) as source text. Neither repository was installed, run or represented as a currently authenticated local integration. An MIT software license does not license the clinical data.

**Bottom line:** public listings now support a precise CTOT-04/01 data request; publications establish real matched assays in related cohorts. Neither fact closes the US four-modality, clinical-label, or local KIDPAN-header gap.
