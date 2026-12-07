# Systematic search strategy (proposed reproducible expansion)

Executed stage: bounded evidence-mapped scoping/rapid review on2026-11-14. This filename preserves the requested structure; **the work is not claimed to be a completed exhaustive systematic review**. No review protocol was registered; no dual-independent screening/PRISMA flow denominator is fabricated. See Search_Log.csv and Biological_Source_Register.csv for exact searches, identifiers, limits and failures.

## Questions and concepts

P: kidney/renal transplant recipients; donor studies separately tagged. I/index: clinical parameters, complement variants/proteins/fragments, urinary EVs/exosomes, miRNA and multimodal prediction. Reference/outcomes: biopsy-defined rejection (TCMR/ABMR separately), sustained dysfunction, graft failure, death and follow-up. Separate concurrent diagnosis from a defined prediction horizon. Initial dataset geography: US, explicitly distinguish mixed-country/non-US cohorts.

## Executed official API strategies

- EuropePMC Q01: `(TITLE_ABS:"kidney transplant" OR TITLE_ABS:"renal transplant") AND (TITLE_ABS:"extracellular vesicle" OR TITLE_ABS:exosomal) AND FIRST_PDATE:[2024-01-01 TO 2026-11-14]` —11 hits/11 returned (pageSize20).
- Q02: `(TITLE_ABS:"kidney transplant" OR TITLE_ABS:"renal transplant") AND TITLE_ABS:complement AND FIRST_PDATE:[2024-01-01 TO 2026-11-14]` —171 hits/20 returned. **Not all171 screened**.
- Q03: `TITLE_ABS:"kidney transplant" AND (TITLE_ABS:"machine learning" OR TITLE_ABS:calibration OR TITLE_ABS:multimodal) AND FIRST_PDATE:[2024-01-01 TO 2026-11-14]` —224 hits/20 returned. **Not exhaustive**.
- PubMed Q04: `"kidney transplantation" AND "urinary extracellular vesicles"` —24 hits/5 IDs returned; no date filter in this smoke/discovery query. Broader plural/synonym terms required for systematic expansion.
- Identifier queries verify selected records (`EXT_ID:PMID AND SRC:MED`) and retrieve selected lawful PMC XML methods/results. Crossref lookup with supplied DOI and actual title confirms registration identity, not result validity.

## Planned expanded database queries

For an actual systematic review, translate concepts to PubMed MeSH/tiab and provider-specific syntax: kidney transplantation/renal allograft; complement/C1q/C4d/C3/CFH/properdin/MASP/MAC; urine/urinary; exosome/extracellular vesicle/small EV; miRNA/microRNA; genomics/polymorphism; risk/prediction/prognosis/calibration/ML. Use synonym/plural expansion and controlled terms; do not pass one Boolean query unchanged across all providers.

Search PubMed and EuropePMC from inception for landmarks and2024–cutoff for update; Crossref/OpenAlex citation relationships; original publishers; official cohorts/repositories. arXiv for computational methods only, label preprints; no transplant clinical efficacy from preprints without validation. Obtain subscription review support for Embase/Scopus/Web of Science if feasible, and record unavailable access rather than claiming it.

## Inclusion/exclusion and deduplication

Include original human transplant biomarker studies; reviews/guidelines/registrations in separate categories; mechanistic studies explicitly labeled; nontransplant methods only as analogies. Exclude unrelated tumor EV/native CKD/donor-only cohorts from recipient risk-model evidence. Deduplicate exact verified DOI/PMID/PMCID/accession. Preserve date conflicts, different articles in same cohort and overlap; two indexes are not two experiments.

## Screening/extraction quality

A future systematic stage requires independent dual screening with adjudication, full texts and supplements, QUADAS-2/appropriate diagnostic tool for diagnostic studies and PROBAST+AI for prediction studies, countable exclusions, current protocol registration and PRISMA reporting. This stage uses explicit structured critique, **not a formal scored risk-of-bias certificate**. Extract patients vs specimens, selection/reference standard, sampling before outcome, assay compartment/QC, normalizer, model specification, calibration, independent sites and access restrictions.
