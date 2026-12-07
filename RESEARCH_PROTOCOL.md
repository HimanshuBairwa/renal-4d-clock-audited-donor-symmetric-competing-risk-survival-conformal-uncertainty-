# Research protocol

Version 0.1 — 2026-11-14. Scope: kidney transplantation, complement biology, urinary EV biomarkers, complement genetics, miRNA and clinically defensible multimodal prediction.

## Review design

An evidence-mapped scoping/rapid review with multiple discovery routes, not a registered exhaustive systematic review. Date cutoff: 2026-11-14. Include peer-reviewed original human transplant studies preferentially; retain reviews, guidelines, mechanistic experiments, preprints and registrations in separately labeled categories. Non-US studies can inform biology/methods; initial training-cohort preference remains US-only. Exclude irrelevant native-kidney/sepsis studies from transplant efficacy claims while retaining justified methodological analogies.

## Discovery and verification

Primary biomedical routes: anonymous PubMed and Europe PMC; DOI checks through Crossref; broad discovery through Exa; independent verification through Tavily and original sources. Official SRTR/OPTN/NIH/ImmPort/GEO/dbGaP/ClinicalTrials.gov sources determine dataset/access claims. OpenAlex/Semantic Scholar/arXiv only if functional and useful; honor rate limits. No hosted AgentRouter WebSearch dependency.

For each search retain provider, exact query, date, limits, returned count and failures. Deduplicate by verified DOI/PMID/PMCID/accession; retain unresolved title matches. Preserve author list, publication/online dates, journal, DOI/PMID, publisher and lawful full-text links. Label access depth: metadata-only, abstract-only, partial full text or full text read. A URL or PMCID is not evidence that full text was read.

## Claim-level extraction

Extract population, unique patients versus specimens, cohort geography, assay compartment, endpoint, sampling relative to outcome, validation split/centers, confidence intervals, statistical/ML methods, limitations and reproducibility. Every quantitative claim needs an original abstract or methods/results locator. Cross-index agreement verifies identity, not independent scientific replication.

## Clinical/methodological safeguards

Distinguish diagnosis from prognosis; prespecify landmark, outcome and horizon after real-data audit. Keep patient IDs, visits and center/time partitions separated. Imputation, normalization, selection, tuning, calibration and fusion belong inside training/resampling partitions. Handle censoring and death competing with graft failure explicitly. Never equate SHAP with causality, or generic C3/C4/C5 abundance with pathway activation. Candidate thresholds require endpoint-specific net-benefit analysis and clinician approval.

## Data/access ethics

No participant-level restricted files without authorized account, data-use approval and required institutional/IRB determination. Public metadata discovery is not clinical-data acquisition. No unauthorized synthetic linkage of cohorts. Check OneDrive suitability and institutional policy before storing sensitive participant-level data.

## Verification gate

At completion, inspect the actual filesystem, validate CSV/JSON/BibTeX where possible, check internal paths and source IDs, run available offline code tests, and report what is still pending. Never claim the full project, data acquisition or clinical validation is complete from documentation alone.
