# Problem formulation

**Status:** research design; no acquired cohort, finalized endpoint or fitted model. Biological interpretation and clinical prediction are separate tasks.

## Population, landmark and proposed horizon

Initial preference: US kidney-transplant recipients, with donor-linked data only where lawful and actually present. Adults/pediatric recipients should not be mixed without justified interaction/transportability analysis. Repeated transplant episodes require explicit eligibility and clustering.

A concrete **candidate research design** for clinician/data review is a day90 post-transplant landmark with a **next365-day horizon**. Proposed dysfunction endpoint: a sustained eGFR decline from a pre-landmark baseline, confirmed on repeat measurements, or dialysis/retransplantation. The percent-decline magnitude, baseline window, confirmation interval, adjudication and reversible-injury rules must be agreed with clinicians and checked against available follow-up. They are **not hardcoded clinical truths** in this workspace. Eligibility requires a functioning graft at landmark and assay results available by prediction time. No outcome is assigned from SHAP or complement abundance.

Alternatives depend on actual data:

- If serial outcomes and urine precede events: genuine prognostic analysis at a prespecified landmark/horizon.
- If only urine paired with biopsy: **concurrent rejection diagnostic study** (TCMR/ABMR or any rejection separately), not future dysfunction prediction.
- If only registry outcomes: graft-failure survival model (return to dialysis/retransplantation) with death as competing event, distinct from general dysfunction. Candidate3-year horizon requires adequate follow-up/events.

Freeze the final target/horizon **after cohort feasibility audit, before outcome-driven model selection**; document changes. Do not choose the horizon yielding the best AUROC.

## Mathematical target

For recipient i at landmark t0, observed information

\[
X_i(t_0)=(X_i^{clin},X_i^{prot},X_i^{geno},X_i^{miRNA}),\quad R_{im}\in\{0,1\},
\]

where R denotes observed usable modalities, not synthetic replacements. The prospective estimand is

\[
p_i(\tau)=P\{D_i\in(t_0,t_0+\tau]\mid X_i(t_0),\text{eligible at }t_0\}.
\]

If D is graft failure and death competes, use cumulative incidence

\[
F_G(\tau|X)=P(T\leq\tau,J=G|X),
\]

not 1 minus a death-censored Kaplan–Meier curve as a real-world absolute probability. A binary Y=1(event by horizon) is valid only when status is adequately observed; an early censored person is not a negative label.

## Outputs and non-outputs

1. Endpoint/horizon-specific calibrated risk with validation context and uncertainty.
2. Feature attribution for the **actual reported function** and output scale.
3. Exploratory complement-associated attribution groups, assay evidence tier and unresolved/shared status.
4. Research report: no automatic treatment, no biopsy replacement, no claim that low risk means complement quiescence.

Complement genotype, urinary EV proteins, miRNA and clinical variables may predict different mechanisms; no deterministic33–50% risk mapping exists in the verified evidence. [iBox2019](https://doi.org/10.1136/bmj.l4923), [iBox2026](https://doi.org/10.1136/bmjmed-2025-002088), [TRIPOD+AI](https://doi.org/10.1136/bmj-2023-078378), [dataset feasibility](../03_Dataset_Research/US_Dataset_Discovery.md).
