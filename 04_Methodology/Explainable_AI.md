# Explainable AI and exploratory complement-segment association

## Evidence hierarchy

1. **Predictive attribution:** explains a chosen fitted function.
2. **Biological association:** feature/pathway annotation relates to observed phenotype.
3. **Biochemical activation evidence:** activation-specific fragment/neoepitope/functional assay in a validated compartment.
4. **Causal mechanism:** perturbation, temporal/causal design and rescue establish a mechanism under assumptions.
5. **Therapeutic target:** clinical efficacy/safety and context-specific evidence.

No automatic transition between these levels. Low SHAP or low risk does not prove quiescence. High SHAP does not select a drug. Output must allow **shared/downstream signal or unresolved**.

## Explain the actual predictive function

For a function F and feature game v(S), Shapley value

\[
\phi_j=\sum_{S\subseteq P\setminus\{j\}}\frac{|S|!(p-|S|-1)!}{p!}
[v(S\cup\{j\})-v(S)],\quad F(x)=\phi_0+\sum_j\phi_j.
\]

Record background/reference population, missing-feature convention (interventional vsconditional), model output and transformed-feature grouping. Correlated inputs and plausible feature coalitions affect attributions; interventional sampling can create physiologically implausible combinations. SHAP's 'interventional' option is an explanation convention, **not a causal intervention experiment**.

TreeSHAP explains supported tree outputs. Raw binary boosted-tree output may be log-odds, not risk percentage points; probability output is model/backend/configuration dependent. For reported F(x)=calibrator(fusion(base_models(x))), base-model TreeSHAP **does not automatically explain F**. Use a model-agnostic explainer/permutation of the full wrapper, validated on actual feature inputs and additivity, or display base explanations separately with an explicit scale label. Nonlinear calibration means σ(φ0+Σφ) is not an additive set of transformed φ percentage effects. Explain each horizon-specific survival/CIF output separately.

## Pathway aggregation without forced route localization

Let w_gj map features to groups, prespecified without outcome optimization. Define

\[
A_{ig}=\sum_j w_{gj}\phi_{ij},\quad M_{ig}=\sum_j w_{gj}|\phi_{ij}|.
\]

A is signed contribution, M magnitude, and M−|A| reveals cancellation. Ensure Σ_g w_gj≤1 and preserve remaining clinical/unmapped contributions so accounting is not double-counted. Shared C2/C4/C4d and downstream C3 must not be assigned to a unique initiating route from annotation alone.

**Preferred grouping:** route-distinct classical candidates (C1Q/R/S); lectin candidates (MBL/MASPs); alternative/amplification candidates (B/D/properdin and regulation-qualified H/I); terminal/downstream candidates (C5a/C5b-9 where measured); **shared/common/regulator bucket** for ambiguous/shared inputs. Total-protein, transcript, genotype and activation assay versions remain separate annotated features. Fractional shared allocations are a sensitivity convention, not evidence of50:50 biochemical contributions. Cross-group interactions and gene variants require qualified mapping, not an automatic active-route label.

## Visual/report outputs after real experiments

Global mean|SHAP| plus stability/uncertainty; local waterfall/force displays; permutation importance on held-out predictions; prespecified interactions and sensitivity to correlated blocks/background cohorts. Explain why a risk changes relative to a reference, not 'why the patient has rejection.' Report availability masks, assay QC, raw/calibrated function and training/population context. Do not display a percentage contribution unless the explained output truly is probability and additivity was checked.

## Orthogonal validation strategy

- Validate EV association/topology and assay specificity: SEC/alternative enrichment, EV markers/non-EV controls, supernatant/free-protein comparison, particle/dilution controls, surface/protease protection and validated antibodies/neoepitopes as appropriate.
- Measure independent activation-specific evidence (e.g. C3 cleavage products, Bb/Ba, sC5b-9/C9 neoepitope, C4d with compartment), not generic MS protein abundance. C4 processing does not distinguish classical/lectin by itself.
- Use biopsy/DSA/complement-binding antibody context where clinically obtained, with blinding and clear limitations. Infection/proteinuria/IRI/recurrence can produce signals without rejection.
- Prespecify biological labels/rules and blinded adjudication **before** testing agreement with XAI; no circular label generated from the same SHAP input.
- Evaluate concordance/discrimination/calibration against orthogonal labels with uncertainty; discordance and unresolved status are reportable outcomes, not errors to tune away.
- miRNA target mechanism: predicted target →site-mutant reporter →mRNA/protein/cleavage readouts →mimic/inhibitor →rescue; assess off-target effects and cell lineage. Therapeutic efficacy remains a separate study.

Sources: [SHAP current API](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html), [SHAP foundation](https://arxiv.org/abs/1705.07874), [Isaksson activation evidence](https://doi.org/10.1152/ajprenal.00300.2021), [MISEV2023](https://doi.org/10.1002/jev2.12404), [complement map](../02_Biological_Background/Complement_Pathway_Mapping.csv), [Banff2022](https://doi.org/10.1016/j.ajt.2023.10.016).
