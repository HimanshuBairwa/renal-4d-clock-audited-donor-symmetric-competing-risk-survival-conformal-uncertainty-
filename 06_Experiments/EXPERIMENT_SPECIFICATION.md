# Experiment specification — not results

The original EXP01–EXP12 below specify the intended **matched renal four-modality** study; those end-to-end kidney outcomes remain unvalidated. The later user-authorized [unified implementation](Unified/RESULTS.md) has now executed real cross-organ clinical forecasting/CIF and separate public-cohort attribution and molecular experiments. Its results, exposure rules, split definitions and exact replay are recorded separately. The [earlier temporal feasibility probes](Temporal_Feasibility/Feasibility_Results.md) remain an immutable baseline.

| ID | Experiment | Required comparison/outputs |
|---|---|---|
| EXP01 | Clinical regularized baseline | Identicaleligible patients;OOF/externalAUROC AUPRC Brier calibration/CIs |
| EXP02 | Clinical +EVprotein | Samecohortincrementalvalue;compartment/LOD/batch sensitivity |
| EXP03 | Clinical +genotype | Donor/recipient separation;carriers;ancestryrelatedness robustness |
| EXP04 | Clinical +EVmiRNA | Platformnormalization;patientclusters;infection/fibrosis confounders |
| EXP05 | Early versus latefusion | Actualpairedoverlap only;nestedbase/meta/calibration;missingpatterns |
| EXP06 | Model comparison | Logistic/ElasticNet vsconstrainedRF/boosting;othermodels only ifjustified |
| EXP07 | Calibration comparison | No posthoc vsparsimonioussigmoid;isotonic only ifadequatedata;finalfunction |
| EXP08 | Ablations | Removeeachmodality;removecomplement;mask-only;clinicalsamecohort |
| EXP09 | Robustness | Time/center/assaybatch;LODimputation;alternativecontrols;classimbalance |
| EXP10 | External validation | Frozenmodelbeforeanyrecalibration;followupCIFifcompetingevents |
| EXP11 | XAI stability | Background/correlation/sharedgroup convention;additivity/rawvsrisk scale |
| EXP12 | Orthogonalbiology | Blindedactivation-specificassayagreement;unresolved/discordantreports |

## Reporting rules

Every run must record dataset/accession/release/manifests, eligibility/patient/sample/event counts, timing/outcome criteria, approvedsplit, model/search/seed/packageversions, preprocessingfitlocations, calibration/cohort, metrics/CIs and failedanalyses. No filledmetric table or figure from simulated data. No comparison across differentpatientcohorts disguised asadded-modalitybenefit.

## Completion criterion

Experiments are scientifically complete only when runnablecode and real-data outputs exist, training/validationdisjointness is audited, uncertainty/limitationsreported and independentvalidation available for any claimed generalization. Current status remains **planned**.
