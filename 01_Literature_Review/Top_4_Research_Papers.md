# Four priority original papers

Selected **2026-11-14** after Exa/Tavily discovery, PubMed/Europe PMC identification, Crossref DOI/title checks and original abstract/methods/results reading. This is a **project-specific reading portfolio**, not an assertion that these are universally the four best transplant papers. No selected paper validates all four planned modalities or identifies an active complement segment from SHAP.

## Ranking rationale

Prioritize direct kidney-transplant relevance, actual EV measurement, patient-matched integration, validation, reproducibility and the immediate Objective 3 gap. Dates alone do not determine value. The four selections cover **integration, US translational validation, complement-associated EV proteomics and EV miRNA with mechanistic experiments**. All are original peer-reviewed articles. The 2026 systematic review is a discovery/field-maturity source, not an original experiment. Loupy 2019 and Raynaud 2026 are essential **prognostic/calibration comparators** outside this direct biomarker shortlist.

| Rank | Paper | Why prioritized | Principal evidence ceiling |
|---|---|---|---|
| 1 | Lim et al. 2024 | Actual multimarker urine/blood/EV integration in a prospective randomized pilot | Only three observed AR cases; arbitrary score, not calibrated probability |
| 2 | El Fekih et al. 2025 | US EV molecular test, cross-laboratory transfer, independent validation and adverse-outcome follow-up | EV mRNA, not planned miRNA/proteins/genotypes; validation n=36 |
| 3 | Levy Erez Daniella et al. 2026 | Recent transplant EV proteomics with complement/classical enrichment and serial samples | Tiny Israeli pediatric pilot; enrichment is not pathway activation |
| 4 | Tajima et al. 2026 | Recent EV miRNA discovery/validation plus cell experiments and public accession | Japanese single center; six discovery samples; diagnosis, not graft-loss prediction |

These are complementary strengths, not four replications of one proposed mechanism. A large externally calibrated survival model has greater prognostic evidence than the tiny biomarker studies; a recent biomarker pilot has greater assay-specific relevance. Read both.

---

## 1 — Integrated omics monitoring pilot (2024)

**Full citation:** Jeong-Hoon Lim, Byung Ha Chung, Sang-Ho Lee, Jong Soo Lee, Yeong Hoon Kim, Man-Hoon Han, Hee-Yeon Jung, Ji-Young Choi, Jang-Hee Cho, Sun-Hee Park, Yong-Lim Kim and Chan-Duck Kim. *Efficacy of Integrated Risk Score Using Omics-Based Biomarkers for the Prediction of Acute Rejection in Kidney Transplantation: A Randomized Prospective Pilot Study.* International Journal of Molecular Sciences. 2024;25(10):5139.

**Published:** 9 May 2024. **DOI:** [10.3390/ijms25105139](https://doi.org/10.3390/ijms25105139). **PMID:** [38791177](https://pubmed.ncbi.nlm.nih.gov/38791177/). **Publisher:** [MDPI](https://www.mdpi.com/1422-0067/25/10/5139). **Lawful full text:** [PMC11121528](https://pmc.ncbi.nlm.nih.gov/articles/PMC11121528/).

**Access depth:** Original abstract and selected full-text methods, results and limitations; not a claim that every supplement was read. Crossref title/authors/date and Europe PMC publication type verified.

**Objective/population:** Prospective randomized controlled multicenter pilot of integrated omics monitoring in high-immunologic-risk kidney transplantation at five Korean tertiary hospitals. **40 adults enrolled**, stable graft function at two weeks; **16 biomarker /19 control completed**. High-risk inclusion examples: ≥5 HLA mismatches, cPRA ≥30%, desensitization, positive flow crossmatch or expanded-criteria donor. Counts are not a 40-event training dataset.

**Modality panel:** Blood mRNA (ARG1, MAPK9, OLR1), urinary-cell mRNA (C1QB, CD3E, CXCL9, IP-10/CXCL10, PSMB9, TIM-3), urinary EV miRNA (miR-21-5p, miR-31-5p, miR-4532), EV hemopexin and tetraspanin-1. Five component biomarkers: the two proteins are separate components. **No complement-SNP block and no validated complement-activation protein panel.** C1QB mRNA is not C1q protein activity.

**Methods/statistics:** Samples at two weeks, then every four weeks for one year; qPCR and Western blot; sum of one point for each component above its component cutoff. Intervention arm scores disclosed for immunosuppression adjustments; control scores withheld. Authors acknowledge equal weights were arbitrary and integrated thresholds unestablished. This was **not a trained calibrated multimodal ML model**. Primary practical outcomes included graft function and biopsy frequency; clinical-test intervention changes verification opportunity.

**Verified numerical results:** Biopsied 2/16 (12.5%) versus 9/19 (47.4%), **p=.027**; AR 1/16 (6.3%) versus 2/19 (10.5%), without significant difference; no between-group eGFR difference. Tacrolimus trough lower at one year in biomarker arm, **p=.006**. Only **three AR diagnoses**; less biopsy can alter observed rejection ascertainment. No supported reduction in graft loss or calibrated probability claim.

**Limitations:** Very small trial, few outcomes, one-year follow-up, arbitrary equal-weight scoring, clinical/ascertainment effects of intervention, no established action cutoff; non-US cohort. Pilot feasibility does not establish efficacy of the full project.

**Reproduce/improve:** Reconstruct documented component score on lawful matched data, treating it as a comparator. Replace arbitrary threshold summation with prespecified regularized modeling and honest fold-local calibration; quantify incremental value over clinical baseline. Prospectively specify biopsy/adjudication policy, calibration, endpoint, sample-size requirements and sensitivity to missing biomarkers. Do not copy treatment rules.

---

## 2 — US ExoTRU translation and validation (2025)

**Full citation:** Rania El Fekih, Kurt Franzen, James Hurley, Brian C. Haynes, Tamara Merhej, Areej Alghamdi, Elliot Hallmark, Shuran Xing, Sonia Kumar, John Choi, Zhabiz Solhjou, Christa Deban, Anis Saad, Ahmad Halawi, Nour Younis, Katherine Cashman, Maribel Dagher, Siawosh K. Eskandari, Soltan Al Chaar, Helmut Rennke, Astrid Weins, Reza Abdi, Anil Chandraker, James F. Markmann, Kassem Safa, Leonardo V. Riella, Matt McFaul, Chris Ventura, Alexandre V. Vlassov, Richard Formica, Camila Macedo, Johan Skog and Jamil R. Azzi. *An Exosomal mRNA Urine Test for Detection and Risk Stratification of Human Kidney Transplant Rejection.* Kidney International Reports. 2025.

**Dates:** Europe PMC first publication **3 February 2025**; Crossref issue date **April 2025**. Keep separate. **DOI:** [10.1016/j.ekir.2025.01.036](https://doi.org/10.1016/j.ekir.2025.01.036). **PMID:** [40303229](https://pubmed.ncbi.nlm.nih.gov/40303229/). **Publisher:** [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2468024925000610). **Full text:** [PMC12034883](https://pmc.ncbi.nlm.nih.gov/articles/PMC12034883/).

**Access depth:** Original abstract plus selected OA XML methods/results, figure description, validation composition and caveats. PubMed HTML extraction failed once; Europe PMC API succeeded. Crossref bibliographic identity verified.

**Objective/data:** Translate an earlier EV mRNA signature to smaller urine volumes/standard qPCR and validate at a separate laboratory. **226 samples /214 patients total across the main training and validation cohorts**: 190 samples from 178 training patients, plus 36 samples from 36 validation patients. The 36 are included in 214. The abstract's biopsy-pairing shorthand does not apply to all controls in the methods (see below). Methods identify BWH, Yale, MGH and Pittsburgh through recruitment/acknowledgment context. Training description: 190 samples, **182** after excluding eight borderline cases; **172 supplementary protocol-biopsy-negative samples** used to increase immune-quiescent representation during optimization. **36 independent validation patients**: 14 biopsy-positive rejection; 22 negatives comprise 12 biopsy-negative plus **10 long-term stable without that biopsy reference**. Do not count all 226 or all supplemental samples as independent biopsy-adjudicated validation cases.

**Biomarkers/methods:** EV mRNA targets migrated from TaqMan OpenArray to custom qPCR. Four-gene any-cause signature **IL32, B2M, CXCL11, PGK1**; separate six-gene TCMR/ABMR signature. Candidate set includes C3 transcript, but the four-gene classifier is **not a complement protein activation assay**. Feature/parameter/threshold selection under five-fold, twice-repeated CV **grouped by donor**, as stated by authors; audit supplementary code before reproducing exact grouping/tuning. Assay transferred to One Lambda/Thermo Fisher for independent laboratory evaluation.

**Verified results:** Abstract reports **94% sensitivity, 52% specificity, 62% PPV** for rejection/significant-inflammation distinction; independent AUC **0.838**; six-gene TCMR/ABMR AUC **0.756**. Positive signature with negative biopsy associated with nearly twice the adverse-outcome risk over five-year follow-up; this is an association, not a calibrated five-year absolute risk model. The manuscript's **45% potentially avoidable unnecessary biopsies** is a diagnostic-performance estimate, **not a randomized intervention proving a 45% clinical reduction**; different endpoints/analysis sets have different specificity/PPV values.

**Limitations:** Small independent cohort, some stable controls without uniform biopsy verification, for-cause enrichment, composite outcome heterogeneity, technology/company interests, no confirmed open participant-level export; no matched complement proteomics/genotypes/EV miRNA. Clinical utility and regulatory status cannot be inferred from a commercial page or author conclusion.

**Reproduce/improve:** Lawfully reproduce assay/score only with adequate method/data access; use it as an EV molecular comparator. Preserve recipient/donor clustering and separate discovery/validation laboratories. Distinguish for-cause diagnosis from pre-event prognosis, then test incremental calibrated landmark risk and uncertainty. Evaluate BK infection, inflammation without rejection, pre-analytic handling and prevalence-dependent predictive values.

---

## 3 — Complement-associated pediatric EV proteomics (2026)

**Full citation (publisher/Crossref display order preserved):** Levy Erez Daniella, Eisner Sigal, Issa Erin, Sabah Idan, Levin Liron, Chalifa-Caspi Vered, Langman Shay, Landau Daniel, Haskin Orly, Alfandary Hadas, Tur-Kaspa Ran, Nesher Eviatar and Zemel Romy. *Detecting hidden threats: proteomic changes in urinary extracellular vesicles are associated with pediatric kidney allograft rejection.* Pediatric Research. 2026;100:856–862.

**Published online:** **22 April 2026**; Crossref print July 2026. **DOI:** [10.1038/s41390-026-04866-z](https://doi.org/10.1038/s41390-026-04866-z). **PMID:** [42020801](https://pubmed.ncbi.nlm.nih.gov/42020801/). **Publisher/full text:** [Nature](https://www.nature.com/articles/s41390-026-04866-z), [PMC13638442](https://pmc.ncbi.nlm.nih.gov/articles/PMC13638442/). Publisher notes funding statement update **22 June 2026**; not a results retraction. Author-name formatting differs between index styles; exact source display strings retained rather than guessing name components.

**Access depth:** Full article body was retrieved, but this review read **selected original methods/results/discussion/data-availability sections**; supplements not analyzed. CC BY 4.0 stated. Binary PDF/source-copy acquisition is pending permission; fetching text does not mean a local PDF exists.

**Population:** Single-center Schneider Children's Medical Center, Israel; May 2021–January 2023. **29 recipients +3 healthy controls**, comprising **7 AR,9 CR,13 stable**; 15 recipients had an indication for biopsy at sample collection. Stable recipients do not have universal surveillance biopsies. Serial samples from **three AR patients**.

**Assay/statistics:** Fresh second-void urine, ultracentrifugation, LC/MS and MaxQuant **2.1.1.0** LFQ; human UniProt, peptide/protein 1% identification FDR; DEP variance stabilization and MinProb; limma differential tests considering sex/batch. One sample per patient selected for cross-sectional analysis; batch correction for displays distinguished from statistical adjustment. GO overrepresentation with background of identified proteins; clusterProfiler, adjusted p<.05. This discovery workflow is not a deployed ML validation pipeline.

**Findings:** **192 differentially abundant proteins** across groups; **125 GO biological processes** enriched among AR-elevated proteins (FDR<.05, count≥5), including complement/classical-pathway terms. AR showed immune-associated and free-hemoglobin changes; CR resembled stable. These establish **protein abundance associations/enrichment**, not an independently measured active classical pathway. No externally validated AUROC, calibrated horizon risk or individual pathway diagnostic accuracy should be invented.

**Limitations:** Small non-US pediatric pilot, selected histology/clinical groups, no surveillance biopsy of stable group, insufficient ABMR/infection analysis, single isolation technique, possible urine/EV fraction contamination and confounding; three serial trajectories cannot establish prospective prediction. Data available from corresponding author on reasonable request, not a verified public raw-MS accession.

**Reproduce/improve:** Request matched raw LFQ/metadata and process spectra independently; verify EV markers/non-EV controls, hematuria/proteinuria and assay batch. Replace pathway-enrichment claims with orthogonal fragment/neoepitope assays and compartment validation. Validate prospectively at independent centers with fixed landmark and clinical baseline. Test whether complement features add information beyond injury/immune-cell composition.

**Lawful supplemental links (not downloaded):** [41390_2026_4866_MOESM1_ESM.pdf](https://static-content.springer.com/esm/art%3A10.1038%2Fs41390-026-04866-z/MediaObjects/41390_2026_4866_MOESM1_ESM.pdf) · [41390_2026_4866_MOESM2_ESM.xlsx](https://static-content.springer.com/esm/art%3A10.1038%2Fs41390-026-04866-z/MediaObjects/41390_2026_4866_MOESM2_ESM.xlsx).

---

## 4 — EV miRNA subclinical TCMR and cell experiments (2026)

**Full citation:** Soichiro Tajima, Miori Ono, Yuto Kawazoe, Hiroshi Noguchi, Tomohiro Shigematsu, Takashi Ogino, Shoji Nakamura, Takahiro Nakamura, Keizo Kaku, Takeshi Hirota, Ichiro Ieiri and Mayako Uchida. *Identification of Urinary Exosomal microRNAs Associated With Subclinical Acute T-Cell-Mediated Rejection in Kidney Transplant Recipients.* Clinical and Translational Science. 2026;19(5):e70572.

**Published online:** **1 May 2026**. **DOI:** [10.1111/cts.70572](https://doi.org/10.1111/cts.70572). **PMID:** [42067915](https://pubmed.ncbi.nlm.nih.gov/42067915/). **Publisher:** [Wiley](https://ascpt.onlinelibrary.wiley.com/doi/10.1111/cts.70572). **Full text:** [PMC13134950](https://pmc.ncbi.nlm.nih.gov/articles/PMC13134950/). **Repository:** [E-MTAB-16238](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-16238); official API verifies title, six array files and release **4 December 2025**. Preserve actual accession; one article-rendered narrative has E-MTAM spelling.

**Access depth:** Original abstract and selected full-text design, qPCR, ROC, limitations and cell-study passages; Crossref/EuropePMC identity checked. Repository metadata read; array files/PDF not downloaded.

**Population:** Kyushu University Hospital, Japan, transplants 2014–2016; **76 enrolled** divided **6 discovery (3 stable,3 sc-TCMR)** and **70 validation patients**. Validation includes **103 samples**: 55 at three months and48 at12 months; 33 patients both visits,22 three-month only,15 twelve-month only. Thus **103≠103 independent recipients**. Residual urine availability/≥3mL requirement limits analyzed samples, although protocol biopsies done at both visits.

**Methods:** Microarray discovery; 38 detected miRNAs; candidates selected with FDR correction and ≥2 or ≤0.5 fold change. qRT-PCR with **hsa-miR-16-5p endogenous normalization**, comparative Ct; do not transplant this control across assays without stability validation. miR-5100/miR-7975 differed at12-month sc-TCMR; cell exposure to TGF-β1 decreased miR-7975 in EVs from proximal tubular epithelial cells. This supports a cellular-source/response hypothesis, **not direct complement-target regulation**.

**Results:** miR-7975 ROC AUC **0.825 (95% CI .698–.953)** in validation diagnostic analysis; miR-5100 **.653 (.503–.803)**; miR-7977 **.620 (.472–.768)**. An IF/TA-associated sc-TCMR subgroup (11 cases) miR-7975 AUC **.858 (.740–.976)** is exploratory, not a new large validation cohort. Do not call a ROC value evidence of calibrated prospective graft-failure probability.

**Limitations:** Six discovery specimens, one center, repeated validation samples, limited assay availability, stage-specific effects, small subgroup, no complement-genotype/proteomics block, no external US validation or verified target gene. Same-patient clustering and time-specific analysis need attention in reproduction.

**Reproduce/improve:** Reanalyze public six-sample arrays as method demonstration with explicit small-n limitations; independently confirm mature miRNA identities and qPCR controls. Seek validation table with sample IDs/time/biopsy and assay measurements; benchmark clinical +miRNA model without sample leakage. For Objective4, validate a specified complement target using mimic/inhibitor, target-site mutant reporter, mRNA/protein/activation readouts and rescue—not target-database links alone.

## Essential papers beyond the four

- [Loupy et al., BMJ2019](https://doi.org/10.1136/bmj.l4923): **7,557** recipients; calibration and US/Europe external validation of long-term graft failure; histology-containing iBox is not a fully noninvasive EV model.
- [Raynaud et al., BMJ Medicine2026](https://doi.org/10.1136/bmjmed-2025-002088): **12,683** recipients /21 centers; different iBox versions, C-index .79–.87, Brier .08–.11; calibration not adequate in every external cohort. Strong warning that discrimination does not guarantee transportable probability calibration.
- [Isaksson et al.](https://doi.org/10.1152/ajprenal.00300.2021): activation-specific uEV/tubular complement evidence, but not initiating-route or rejection-specific diagnostic validation.
- [Seo et al.2023](https://doi.org/10.3389/fimmu.2023.1190576): larger Korean EV miRNA discovery108/validation260 with GEO GSE230858.
- [Ambarsari et al.2026 systematic review](https://doi.org/10.1097/TP.0000000000005880):16 heterogeneous uEV rejection studies through November2025; field maturity and standardization gaps. Abstract-only here; not a reproducible meta-analysis conducted by this project.

## What the portfolio does not establish

No paper here supports a universal 33–50% dysfunction probability from complement activation, a universal 10–30% intervention range, four-modality US data availability, or causal localization from SHAP. Original numerical findings are cohort/endpoint/assay specific. The attainable novelty is **prospective, matched, compartment-aware multimodal prediction with honest calibration and orthogonal biological validation**, not a proven clinical pathway-localization device.
