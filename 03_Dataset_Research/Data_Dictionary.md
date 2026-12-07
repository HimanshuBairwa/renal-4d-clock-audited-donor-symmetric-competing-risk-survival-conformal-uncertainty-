# Proposed target data dictionary (not provider columns)

All names below are a **canonical design contract**, not verified fields in SRTR/CTOT/GEO. Final mappings must reference actual acquired dictionaries and retain units, coding, provenance and timestamps.

| Canonical entity/field | Meaning | Validation requirement |
|---|---|---|
| recipient_id | Stable pseudonymous recipient key | Nonmissing; same recipient across visits; no direct identifiers |
| transplant_id / donor_id | Transplant episode and donor linkage | Distinguish retransplant; validate donor-recipient relationship |
| center_id / country | Recruitment site/geography | US-only initial modeling; documented site mapping and permission |
| transplant_date | Temporal origin | Real date or provider-preserved relative time; consistent deidentification |
| landmark_time | Time when prediction is issued | Before all outcome observations used as labels |
| specimen_id / collection_time | Urine/blood aliquot and collection | Patient, modality and batch linkage; measured before/at landmark |
| result_available_time | When assay could be used in practice | Collection alone insufficient if assay result arrives later |
| donor_age_years / donor_type | Donor age and living/deceased | Provider coding, ranges, unknown codes; do not assume exact columns |
| hla_mismatch / cold_ischemia_hours | Histocompatibility/preservation | Definition, units, completeness and relevant time |
| recipient_age_years / bmi | Demographic/anthropometric variables | eGFR age component and collinearity review |
| creatinine / egfr / proteinuria | Renal function/injury | Units/equation/date/ratio type; avoid counting eGFR as independent raw assay |
| immunosuppression / prior_rejection | Pre-landmark treatment/history | Dated history; future treatment is leakage |
| proteomics_feature_id | Protein or peptide identifier | UniProt/gene mapping, isoforms, abundance scale, normalization, LOD and QC |
| compartment / analyte_form | EV cargo/surface/corona/free urine/plasma/tissue; total/fragment/neoepitope | Mandatory for complement inference; no C4d claim from shared C4 peptide |
| ev_isolation / ev_qc | Isolation protocol, markers, particle counts, non-EV controls | Cross-site comparability and contamination controls |
| variant_id / genome_build / dosage | HGVS or chr:pos:ref:alt; build; 0–2 dosage | Strand/allele harmonization; donor vs recipient genotype; quality/INFO; no missing=reference |
| mirna_id / mirna_value | Mature miRNA with arm/assay version and abundance | Raw counts vs Ct vs relative expression; endogenous/spike-in normalization; isomiRs |
| assay_batch / instrument / qc_flag | Technical provenance | Confounding, failure reason and batch/center leakage evaluation |
| endpoint_type / event_time | Adjudicated rejection, sustained dysfunction or graft loss | Prespecified definition; observed endpoint not equivalent to biomarker label |
| censor_time / death_time | Last adequate follow-up and competing death | No missing outcomes converted to negative class |
| modality_available_mask | Observed usable modalities | Not an inferred/measured modality; reasons retained |

## Relational cardinality

Recipient 1→many transplants; transplant 1→many landmarks; landmark 1→many specimens; specimen 1→many assay features. Genotype is static per donor/recipient but sample QC/version may vary. Do not assume joins are one-to-one. Join audit must quantify duplicates, exclusions, temporal tolerance and overlap before producing a modeling table.

For paired modalities, retain a documented specimen/visit matching rule based on clinical timing and assay availability. 'Nearest sample' can select future measurements; forbid it unless the chosen measurement is already available at the prediction time. A canonical dictionary is not evidence that all modalities were collected.
