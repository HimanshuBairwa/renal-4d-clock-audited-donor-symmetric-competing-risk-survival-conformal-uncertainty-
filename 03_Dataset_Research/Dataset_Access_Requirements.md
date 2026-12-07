# Dataset access requirements and acquisition plan

Updated 2026-11-14. No requests submitted and no fees paid. Public metadata access is distinct from permission for participant-level files, biospecimens, linkage or reidentification.

## Recommended order

1. **ImmPort CTOT-04/01/08**: review the current study download interface and package manifests. Read current ImmPort terms and identify whether each clinical/assay file can be lawfully downloaded anonymously or needs a user account. Save release version, original filenames, checksums and table relationships. Do not infer public patient-level availability from a publicly readable study summary.
2. **Center collaboration**: request a feasibility inventory for same-patient clinical + urinary EV proteins + urinary EV miRNA + donor/recipient genetics; ask about consent for secondary research, number of outcomes, prospective sample timing, biopsy adjudication, batch metadata and external-validation cohort.
3. **SRTR**: only after institution/user approves cost and security plan. [Policy](https://srtr.hrsa.gov/requesting-data/data-requests/): DUA, research/security plans; DUA renewal every three years. Ordinary initial SAF $1,000, update $500; eligible student initial SAF $200 with academic-status documentation and student as PI; enhanced/linkage programming $125/hour plus SAF, estimate required before programming. Request contact is `srtr@srtr.org`; no email has been sent. Linkage requires IRB and HRSA authorization; deidentified individual data still have restrictions.
4. **dbGaP GEN03**: public study metadata is accessible; individual genotypes and controlled phenotypes require authorized investigator/institutional processes, relevant data-access committee approval and compliance with consent restrictions. [Study](https://www.ncbi.nlm.nih.gov/gap/advanced_search/?TERM=phs001667). Check consent code, collaborator eligibility, international investigator conditions, security requirements and data-use limitations. An unrestricted summary-statistics flag does not authorize individual SNP downloads.
5. **NIDDK FAVORIT/APOLLO**: verify current data/biospecimen release and request processes, geographic subsetting and consent; do not assume the APOLLO participant-results return mechanism is researcher data sharing.
6. **Non-US GEO/BioStudies**: if user retains US-only initial modeling, use metadata and assay-method reproduction separately. Raw-file acquisition must preserve source filenames and license/terms; patient-level multimodal fusion remains unavailable.

## Security/IRB gate

The project root is inside **OneDrive**. Do not place controlled clinical/genomic data here until institutional policy explicitly permits its synchronization, accounts and access controls. If an approved environment must be elsewhere, that conflicts with the user's root restriction and needs a user/institutional decision; do not silently relocate data. Consult the IRB about exemption, secondary-use approval and genetic-data constraints; this workspace cannot make legal/ethics determinations.

For every acquired package record: dataset/accession/release; requesting investigator and approval reference (not secrets); license/DUA terms; download time and original URL; original filename/media type/size/SHA-256; patient/specimen granularity; dictionary version; permitted analyses; withdrawal/deletion requirements; expiration; retention; whether results can be redistributed.

## Draft feasibility request (not sent)

> We are studying noninvasive, landmarked kidney-graft risk prediction using clinical data, urinary EV complement proteins and activation-specific assays, complement genotypes and urinary EV miRNA. Could your team provide a data/samples inventory stating unique recipients, donor-recipient genotype linkage, available visits and timestamps, biopsy/outcome definitions and counts, assay platforms/batches, matched-modality overlap, consent/secondary-use restrictions and possible external-validation subsets? We seek a lawful collaboration or data-use process, not identifiable participant information by email. Please also advise whether the relevant dataset dictionary/manifest can be shared before an application.

## Acquisition gate result

Pending. **No actual dataset exists in this workspace.** Therefore Missing_Data_Analysis.md contains an audit protocol, not calculated missingness, and Data_Dictionary.md defines a proposed target contract, not claims about provider columns.
