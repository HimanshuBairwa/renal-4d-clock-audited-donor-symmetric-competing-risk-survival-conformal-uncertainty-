# US dataset discovery and feasibility

Evidence cutoff/retrieval: **2026-11-14**. This is a bounded, multi-route discovery audit, not proof of absence from every repository. No participant-level dataset has been acquired or audited. See Dataset_Comparison.csv, Feature_Availability.csv and Dataset_Access_Requirements.md.

## Decision

**No verified, downloadable, patient-matched US kidney-transplant cohort containing clinical parameters + urinary EV complement proteomics + complement genotypes + urinary EV miRNA was established.** Public US clinical/urine-transcript resources are useful; public US EV proteomics includes pooled discovery data; a US complement-genetic clinical cohort exists but is selected for TMA/C3G and has no verified matched EV modalities. These are not interchangeable training tables.

Recommend **CTOT clinical/urine-biomarker reproducibility first, parallel access negotiations for a genuinely matched cohort**, and optional separate modality assay/method development. SRTR is a strong clinical/outcome resource but cannot supply the missing EV/genetic/miRNA modalities by itself. Do not represent a CTOT urinary-cell mRNA model as the project's urinary-exosomal miRNA model.

## Confirmed resources

### DS01 — SRTR Standard Analysis Files (SAFs)

Official pages describe US candidates, donors, recipients and follow-up from **1987 onward**, quarterly SAS releases, person-level linkage between candidate/donor/transplant/follow-up files and an accompanying dictionary. Transplant files include immunosuppression, histocompatibility and crossmatch information; follow-up includes status and immunosuppression. This verifies *domains*, not every proposed variable name or completeness in a specific release. A kidney-only cohort size depends on dates and inclusion rules; no current extract was purchased. Dense serial eGFR/proteinuria, biopsy-adjudicated phenotypes and four omics blocks are not established by the overview.

SAF access requires DUA, research plan and security plan; linkage additionally requires IRB and HRSA approval. Current published fees: $1,000 initial / $500 update; eligible student initial SAF $200; extra programming $125/hour. **Do not spend or submit a request without approval.** [Overview](https://srtr.hrsa.gov/requesting-data/about-srtr-standard-analysis-files-safs/) · [Policy](https://srtr.hrsa.gov/requesting-data/data-requests/).

### DS02 — OPTN / UNOS data route

[HRSA OPTN Data Reports](https://www.hrsa.gov/optn/data-calculators/data-reports) provides national reports and a request route; members with access are directed to the UNOS Service Portal. Aggregate public tables are not participant-level model inputs. OPTN and SRTR are overlapping registry routes, not independent external-validation cohorts merely because two agencies export files. Confirm current STAR/request terms with the provider rather than relying on historical UNOS policy.

### DS03 — CTOT-01 / ImmPort SDY557

**Geography correction (29 Nov):** [NCT00308802](https://clinicaltrials.gov/study/NCT00308802) lists nine sites across the United States **and Canada**, 280 actual enrollment, March 2006–July 2011. It is not a US-only training cohort by default. [NCT01974999](https://clinicaltrials.gov/study/NCT01974999) is a separate retrospective follow-up of 184 participants, also US/Canada. Restrict by an authorized site variable if US-only eligibility is required; do not classify by country of repository. See the [release audit](ImmPort_Release_Audit.md) for directly observed DR58 catalog entries and registration requirements.

[Study](https://www.immport.org/shared/study/SDY557), DOI **10.21430/M3OPJVGUBK**, reports **280 subjects**, start **2006-03-01**. Nonrandomized observational monitoring; primary composite comprises death-censored graft failure, clinically evident rejection or strictly defined histological abnormalities; secondary GFR change 6–24 months. Published urinary chemokines and immune assays are relevant noninvasive comparators. Public study metadata does not prove a released complement-EV/genotype/miRNA block. Download package, manifest, clinical tables and subject/specimen IDs must be inspected before final suitability decisions. ImmPort 'data completeness 2' is a repository description, **not 0% missingness**.

### DS04 — CTOT-04 / ImmPort SDY479

**Release detail (29 Nov):** the DR58 public catalog lists `CTOT04_DataDictionaryReport.pdf`, `CTOT04_DataDictionaryReport_Instructions.pdf`, an annotated case-report form, `urinemrna_ref_ctot04.txt`, and `biop_ref_ctot04.txt`. These are observed filenames, not audited columns. The parent study also has a [paired urine metabolite/cell-mRNA publication](https://doi.org/10.1681/ASN.2015010107); a linked paper does not certify that a metabolite matrix is released. [Public catalog evidence](ImmPort_Release_Audit.md).

[Study](https://www.immport.org/shared/study/SDY479), DOI **10.21430/M3YP3ROBVT**. Urinary-cell mRNA, targeted qPCR and sequential urine collections; donor/recipient clinical/outcome context is relevant. Repository **494 subjects**, [ClinicalTrials.gov NCT00337220](https://clinicaltrials.gov/study/NCT00337220) **492 actual enrollment**, landmark publication **485 recipients / 4,300 urine specimens**. These source-specific denominators are retained, not silently reconciled. Trial: US, five listed locations, June 2006–December 2010. Repository objectives include eGFR at 12/24/36 months; verify actual files/follow-up, not just intended objectives. This is **cell-pellet mRNA, not miRNA or EV proteomics**. Latest repository release seen: DR58, 2025-10-30. [2013 primary study](https://doi.org/10.1056/NEJMoa1215555).

### DS05 — CTOT-08 / ImmPort SDY1402 (PROGENI-KI)

[Study](https://www.immport.org/shared/study/SDY1402), DOI **10.21430/M3Z4SLIS4Q**, reports **307 subjects**, start **2011-03-01**; planned cohort denominator 300 in endpoint narrative. Prospective serial blood/urine with protocol biopsies, 24-month follow-up, AR/SCAR and CAN/IFTA biomarker objectives. 'Proteogenomics' and lay descriptions of 'genetic markers' **do not prove germline SNP genotypes, urinary EV miRNA or complement-EV proteins** in downloadable files. Blood gene expression/dd-cfDNA reports need separate assay, cohort and access verification. The [completed parent registration NCT01289717](https://clinicaltrials.gov/study/NCT01289717) confirms 307 actual participants at US sites. A [peer-reviewed 2026 linkage analysis](https://doi.org/10.34067/KID.0000001167) reports 275 evaluable participants linked to long-term SRTR outcomes; this supersedes reliance on the [2025 poster](https://www.feinberg.northwestern.edu/sites/transplant/images/1663_fleming-wtc-2025.pdf) for the existence of the investigator linkage. It does **not** make their linked files available here or authorize a new linkage. [Singla et al.](https://doi.org/10.2215/CJN.0000001075) explicitly distinguish CTOT-08 discovery from Northwestern MKBS validation (NCT01531257).

### DS06 — NIH/NHLBI EXORT / Johns Hopkins

[Official EXORT database](https://esbl.nhlbi.nih.gov/helixweb/Database/EXORT/) contains **1,989 proteins**, four biopsy-phenotype pools (TI, CMR, AMR, nonspecific). Adult Johns Hopkins transplant urine, consent/IRB described. Data are **pooled** to avoid participant identification; median-normalized spectral counts are group-level, not a set of 1,989 patients. Site labels intrinsic versus extrinsic proteins; extrinsic may reflect filtered plasma proteins nonspecifically associated with EVs. Excellent compartment/assay discovery resource; unusable for participant-level risk modeling, calibration or patient-level fusion. Database date December 2011; [2026 NIH Figshare archive](https://nhlbi.figshare.com/articles/dataset/ESBL_Urinary_Exosome_Proteins_Data/32101606) is a republishing/archive date, not a newly recruited cohort. [Original study](https://pmc.ncbi.nlm.nih.gov/articles/PMC3809079/).

### DS07 — Stanford/UCSF/PNNL EV proteomics

[Sigdel et al.](https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2014.00057/full), nominal journal year 2014 / publisher posting 2015-01-05: **30 urine samples (10 AR, 20 non-AR)** selected from pediatric/young-adult Stanford biobank (2000–2009), with biopsy matching before treatment intensification. Whole-urine versus EV proteomics; 349 EV proteins, 70 unique to EV fraction. Individual clinical/longitudinal/genotype/miRNA exports and lawful current raw-data accession remain unverified. Seek author collaboration; do not assume biobank samples are publicly obtainable. A [larger whole-urine study](https://pmc.ncbi.nlm.nih.gov/articles/PMC5221536/) involved 396 recipients (245 discovery urine samples /151 validation); whole urine is a distinct compartment.

### DS08 — US ExoTRU cohorts

[El Fekih et al., 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12034883/), DOI **10.1016/j.ekir.2025.01.036**: 226 urine samples /214 patients total: 190 samples from 178 training patients and 36 samples from 36 independent validation patients. Ten long-term stable validation controls did not have the matched biopsy reference. Targeted **EV mRNA**, not EV miRNA/proteomics or germline genotypes. The 4-gene any-cause inflammation/rejection signature (IL32, B2M, CXCL11, PGK1) cannot supply a complement-protein block. Potential collaboration/comparator; patient-level research export not verified, commercial interests and protocol access need review. Four recruiting centers are described in original methods. Not an accessible unified dataset merely because the article is OA.

### DS09 — Washington University complement-genetic cohort

[Ren et al., 2021](https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2021.775280/full): **76 transplant patients (60 TMA, 16 C3G)**; complement sequencing and functional CFH variant experiments. This selected clinical cohort is not a general rejection-risk population and has no verified matched EV proteomics/miRNA. Collaboration required for any participant-level export; no unrestricted clinical download established. Valuable orthogonal genetics/functional-design precedent, not a transfer-ready training set.

### DS10 — GEN03 / dbGaP phs001667.v1.p1

[Official dbGaP](https://www.ncbi.nlm.nih.gov/gap/advanced_search/?TERM=phs001667): **1,404 subjects/samples**, **962 recipients +442 donors** in summary; SNP-array Axiom_Transplant, 25 phenotype datasets and 265 variables in study-content metadata. Do not call all 1,404 subjects recipients. [Trial NCT01714440](https://clinicaltrials.gov/study/NCT01714440) lists **1,552 actual enrollment**, US **and Canada**, 2012-08–2017-01. Published genotype analyses have further ancestry/assay-defined subsets (e.g. 874 GEN03 recipients). Controlled genomic data access; public summary results are not participant genotypes. Complement variant coverage, donor-recipient linkage and US-only site eligibility must be verified after permission.

Related DeKAF [NCT00270712](https://clinicaltrials.gov/study/NCT00270712): 3,175 actual enrollment, US/Canada, 2005-10–2018-12-31; not equivalent to an analytic GWAS subset of 2,339. [Published methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC6597284/) describe selected SNP-array recipient analyses. Cohort overlap/relatedness requires investigation before 'external' validation.

### DS11 — APOLLO

[Official network](https://theapollonetwork.org/) / [NCT03615235](https://clinicaltrials.gov/study/NCT03615235): US APOL1 donor/recipient study; current registry status active, not recruiting; **5,000 estimated enrollment**, estimated completion 2027-05-30. These are planned counts, not an available 5,000-recipient dataset. APOL1 is not a complement-pathway gene. Registered 'IPD sharing' narrative concerns return of genotype results to participants/families; it must not be interpreted as an unrestricted research-data download. No four-modality release established.

### DS12 — NIDDK FAVORIT

[Repository study 17](https://repository.niddk.nih.gov/study/17): transplant cardiovascular/vitamin intervention trial; clinical renal function, graft failure/mortality and urine microalbumin/creatinine domains. Repository tables include a **4,110-record randomization dataset /413 variables**, not 4,110 EV samples. The cohort is reported as US/Canada/Brazil in prior literature; original method confirmation was not completed in this stage (the PMC XML retrieval failed). US-only eligibility remains unresolved until source methods, site variables and permission are audited. Endpoint/action differs from rejection. No complement-EV/genotype/miRNA block confirmed. AASK/CRIC and ALTOLD are **not recipient rejection cohorts**; do not use native CKD or living-donor data as substitutes.

## Non-US resources: method development only unless preference changes

- **GSE230858 (Korea)**: [official GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE230858), urinary EV miRNA NanoString discovery **108** recipients; original study validation **260**, not necessarily included in GEO. [Seo 2023](https://doi.org/10.3389/fimmu.2023.1190576). Public SOFT metadata endpoint worked even when HTML extraction failed. No unified US claim.
- **E-MTAB-16238 (Japan)**: [official BioStudies](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-16238), [API metadata](https://www.ebi.ac.uk/biostudies/api/v1/studies/E-MTAB-16238); released 2025-12-04. Six microarray discovery files verified; validation 70 patients/103 urine samples described in [Tajima 2026](https://doi.org/10.1111/cts.70572), not automatically all deposited. Article narrative contains E-MTAM spelling; official accession is **E-MTAB**. No complement genotype/protein block established.
- **Israel pediatric EV study 2026**: 29 recipients +3 controls, author-on-request data; no generalizable four-modality US dataset. [Original publisher](https://www.nature.com/articles/s41390-026-04866-z).

## Integration rules and next decision

Separate cohorts can support independent modality pipelines, feature dictionaries and candidate panels. They cannot estimate within-person cross-omics interactions, train a matched late-fusion meta-model or validate calibrated combined risk without an overlapping labeled cohort. Knowledge-based feature alignment is not participant linkage. Transfer learning/domain adaptation needs shared assay features, compatible endpoints and actual target validation; small high-dimensional cohorts do not justify deep learning by themselves.

Proceed with an inventory request for CTOT manifests and dictionaries; audit subject/sample/time/outcome structure first. In parallel seek a US center that can measure complement activation-specific assays, EV proteins and miRNA on the **same prospective urine aliquots**, and separately consent donor/recipient genetics. Keep genotype static and longitudinal measurements landmarked. Acquire clinical registry data only with DUA/security approval. A new prospective matched cohort is the scientifically strongest route to the complete original objective.

## Coverage limits

Exa/Tavily, PubMed/Europe PMC, official ImmPort/SRTR/HRSA/NCBI/BioStudies/ClinicalTrials.gov and targeted NIH/repository searches were used. A bounded Synapse/Zenodo/ProteomeXchange query returned unrelated tumor/healthy-EV/tissue studies, not a matched transplant dataset. Web of Science/Scopus subscription access was not available; Google Scholar not exhaustively searched; no claim of exhaustive absence. No restricted-data application or email was submitted.
