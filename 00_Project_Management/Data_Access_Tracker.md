# Data access tracker

Updated 2026-11-29. No provider application, linkage request or fee was submitted. **User-supplied local STAR part 002** was inspected in Downloads without extraction or transmission of participant rows; see [audit](../03_Dataset_Research/STAR_Part002_Audit.md). Obtain only the header/release dictionary first, or the local path to the authorized part containing `KIDPAN_DATA.csv`. Release identity, linkage permissions and suitability for clinical data storage in OneDrive are not verified. Other sources below remain leads.

**Temporal methods-only resource:** [Yozgat public CC BY 4.0 workbook](https://doi.org/10.6084/m9.figshare.24988658.v1) verified and processed in memory. It contains first-week urine mass-spectral profiles, not US EV/genotype data. [Independent replication and additional data requirements](../08_Documentation/Temporal_Reconstruction_and_Data_Sufficiency.md). No subject records were uploaded or retained. A separate ASL MRI study and two joint-model clinical cohorts list data on request; no request was sent.

| Priority | Resource | Verified state | Required next action | User/institutional gate |
|---|---|---|---|---|
| 1 | CTOT SDY479/557/1402 | SDY479/557 DR58 public catalogs and dictionary filenames verified; registered download required. SDY1402 catalog file list unverified. CTOT-01 includes Canada. | Start with the SDY479 manifest, curation notes and dictionary under approved access; confirm actual clinical/specimen/assay linkage before obtaining additional files. See [release audit](../03_Dataset_Research/ImmPort_Release_Audit.md). | No sign-in, download, linkage permission or approval for cloud-synced participant data assumed |
| 1 | US matched center cohort | No verified four-modality export | Send reviewed feasibility request; assess overlap/outcomes/consent | User approval before contact; PI/IRB collaboration |
| 2 | NIH EXORT | Public pooled group proteomics | Save lawful source table/manifest; use as assay reference only | No patient-risk training from pools |
| 2 | SRTR SAF | Policy/cost verified; no data purchased | Budget, DUA, security/research plan; student discount eligibility | Explicit spend and institutional approval |
| 3 | dbGaP GEN03 | Public genotype/phenotype metadata; controlled participant data | Consent review, investigator eligibility, country/variant dictionary | Authorized account/DAC and security approval |
| 3 | WUSM complement cohort | Publication; no data release confirmed | Clinical collaboration feasibility | Contact and secondary-use approval |
| 3 | APOLLO/FAVORIT | Study metadata; not unified complement EV resource | Current release/access review and geographic audit | Institutional approval; no inferred IPD download |
| Method only | GSE230858 /E-MTAB-16238 | Public nonUS miRNA metadata | Optional assay reproduction, isolated from US model | User decision if nonUS training proposed |

## Public-resource follow-up — 29 November 2026

[Accession and form audit](../03_Dataset_Research/Public_Accession_Deep_Dive.md): GSE128347/128348 have 435 combined public urine cell-free RNA sample columns, not a verified EV-specific or rejection-labeled cohort. GSE142667 has biopsy-linked urinary-cell diagnostic groups; GSE230858 has non-US uEV-miRNA discovery labels. PXD005219/PXD021344 are from the same German parent study; PXD065380 describes Mexican participants despite a French repository country field. Consider these as separate methods resources, not an entitlement to clinical linkage. Retrieve the authorized KIDPAN header/dictionary first; federal OIRA form lists can help interpret timing but not recover column positions.

## Storage blocker

Controlled clinical/genomic data must not enter this OneDrive root until approved for synchronization/storage by the institution. Metadata and authored research documents are currently the only data-related artifacts. PDF/source-copy command was permission-blocked; no bypass attempted.
