# Complement biology and the limits of pathway identification

Evidence cutoff: 14 November 2026. This is a bounded evidence map, not an exhaustive systematic review or a diagnostic guideline. Source IDs resolve to `../01_Literature_Review/Biological_Source_Register.csv`, which preserves identifiers, exact discovery/verification queries, access depth, evidence locators and retrieval failures.

## Biological architecture

Complement is a network of soluble proteins, cell-surface regulators, receptors and locally produced components. Classical, lectin and alternative routes overlap downstream. They converge on C3 cleavage, then C5 cleavage and terminal complex formation. The alternative pathway also amplifies C3b generated through either of the other routes. A downstream signature therefore cannot, by itself, reveal the initiating route. Liver-derived circulating complement, donor-kidney synthesis, infiltrating immune cells and locally deposited fragments can all contribute to an allograft signal [BIO01](https://doi.org/10.3390/cells12050791).

- **Classical:** C1q recognition activates C1r/C1s; C1s cleaves C4 and C2.
- **Lectin:** MBL, ficolins and collectins recognize appropriate ligands; associated proteases lead to C4/C2 cleavage. MASP proteins have distinct functions; MASP-3 also connects to factor-D maturation rather than being a generic C4-cleaving marker [BIO20](https://doi.org/10.4049/jimmunol.1900605).
- **Alternative:** C3 hydrolysis and/or surface C3b recruit factor B; factor D cleavage yields Bb, allowing C3bBb formation. Properdin stabilizes convertases, while factor H, factor I and membrane regulators limit propagation.
- **Terminal:** C5 cleavage produces C5a and C5b; C5b recruits C6–C9 to form C5b-9. This is shared convergence, not a fourth independent initiation route.

Many sources use the traditional classical/lectin C3-convertase name **C4b2a**; others, including BIO01, use revised C2-fragment nomenclature **C4b2b**. The difference is nomenclature, not a different pathway. Record the convention used in an assay or database.

## What each measurement can support

| Observation | Defensible interpretation | Not established |
|---|---|---|
| Total C1q, MBL, C3, factor B or C5 abundance | Component abundance in the measured fraction | Enzyme activation, functional flux or causal injury |
| Standard bottom-up LC-MS peptides assigned to C3/C4/C5/C9 | Protein sequence represented in a preparation | Intact versus cleaved protein, C4d identity or assembled MAC, unless peptides/assay specifically establish these forms |
| Activation-specific C3 fragments | C3 processing/deposition in the sampled compartment | Alternative initiation; C3 is shared |
| Validated C4d immunostaining/neoepitope measurement | Prior C4 processing; interpret with tissue/site and clinical context | Classical-only activation; C4d is shared classical/lectin |
| Validated Bb/Ba measurement | Factor-B cleavage and alternative-pathway engagement | Alternative initiation as opposed to amplification of classical/lectin activation |
| C5a or C5b-9-associated C9 neoantigen | C5/terminal processing, depending on assay specificity | The initiating pathway, rejection specificity or a treatment indication |
| GO enrichment, SHAP attribution or pathway membership | Annotation-based or model-associated evidence | Biochemical activation, causality or drug responsiveness |

C4A/C4B gene or protein annotations are not the cleavage products C4a/C4b. A peptide from the C4d region can also occur within uncleaved C4; sequence location alone is not a C4d activation assay.

## Specimen compartments must remain separate

**Biopsy tissue** localizes deposition and injury but is neither a plasma nor a urine assay. **Plasma/serum** reflects systemic supply, consumption and activation; collection can create ex-vivo activation. **Whole urine** contains soluble proteins, fragments, cells and vesicles. An **EV-enriched urinary preparation** can contain true intravesicular cargo, membrane-associated molecules, an external protein corona and co-isolated free proteins. These categories require different controls and different names. Size, EV database overlap or detection of CD9/CD63/CD81 does not prove that every complement protein is vesicle-associated [BIO03](https://doi.org/10.1002/jev2.12093), [BIO06](https://doi.org/10.1002/jev2.12404).

## Kidney-transplant evidence and current ceiling

Isaksson et al. measured activation-specific C3 products and a C5b-9-associated C9 neoantigen in urine/plasma, with additional nephron-enriched uEV analyses. Findings supported proteinuria-associated intratubular complement processing and proximal-tubular membrane association. They did **not** establish a validated urinary EV classifier of classical versus lectin versus alternative initiation [BIO07](https://doi.org/10.1152/ajprenal.00300.2021).

Braun et al. provided longitudinal transplant suEV proteomics and explicitly discussed possible co-precipitation of free C3, albumin and uromodulin. A GO term labeled “complement activation” remains an abundance/annotation result [BIO08](https://doi.org/10.1002/jev2.12026). The 2026 pediatric pilot reported complement/classical-pathway enrichment among differentially abundant proteins, with 29 recipients and three healthy controls in Israel. It strengthens the biological rationale for follow-up, not activation proof or US-cohort availability [BIO05](https://doi.org/10.1038/s41390-026-04866-z).

## Risk and intervention assumptions

No included source validates a universal **33–50% graft-dysfunction risk** assigned from complement activity, or a universal **10–30% intervention threshold** for a uEV-based multimodal model. These remain unsupported project proposals, not estimates derived here. Disease-specific recurrence strata in aHUS guidance must not be transferred to generic rejection or graft-loss prediction [BIO16](https://doi.org/10.1016/j.kint.2016.10.005).

Define the clinical endpoint, landmark and horizon before estimating risk. Intervention thresholds require external calibration, an explicit proposed action, benefit/harm and cost assessment, endpoint-specific net-benefit analysis, and clinical oversight. Neither low predicted risk nor an undetected EV analyte proves a quiescent complement pathway. The immediate defensible output is **exploratory complement-segment association with compartment-qualified evidence**, not pathway-directed prescribing.
