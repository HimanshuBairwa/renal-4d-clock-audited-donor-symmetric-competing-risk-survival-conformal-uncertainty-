# End-to-end architecture diagrams

Monochrome Mermaid **source diagrams**, not quantitative result figures and not yet visually rendered/verified. All branches are research design; no real clinical risk model exists. Labels carry meaning without color.

## 1. Complement network and measurement limits

```mermaid
flowchart TD
  A[Antibody or immune-complex recognition] --> C[Classical C1q C1r C1s]
  B[Lectin recognition MBL or ficolins] --> L[MASP enzymes]
  C --> CL[Shared C4 and C2 convertase machinery]
  L --> CL
  CL --> X[C3 cleavage and C3b]
  AP[Alternative tick-over or surface amplification] --> AX[Factor B Factor D properdin]
  X --> AX
  AX --> X
  R[CFH CFI membrane regulators] -. regulation .-> X
  X --> Y[C5 convertase and C5 cleavage]
  Y --> AN[C5a inflammatory signaling]
  Y --> MAC[C5b through C9 terminal complex]
  CL -. measured form matters .-> M1[C4d supports C4 processing not unique classical route]
  X -. measured form matters .-> M2[Total C3 is not proof of cleavage or initiating route]
  MAC -. measured form matters .-> M3[Assembled or neoepitope C5b-9 is downstream evidence]
```

Classical/lectin converge, alternative amplifies and terminal is shared downstream. Arrows are biological organization, not causal evidence extracted from SHAP. Source: [Complement_System](../02_Biological_Background/Complement_System.md).

## 2. Matched multimodal data contract

```mermaid
flowchart LR
  K[Recipient transplant episode landmark and lawful consent] --> C[Clinical donor and recipient history]
  K --> U[Pre-landmark urine specimen and aliquots]
  U --> P[EV protein and activation-specific assays]
  U --> M[EV miRNA assays]
  K --> G[Separate donor and recipient genotypes]
  C --> J[Audited IDs times units QC and actual overlap]
  P --> J
  M --> J
  G --> J
  J --> T[Modeling view with observed modality mask]
  S[Unrelated cohorts or pooled EXORT groups] -. NOT a patient-level join .-> N[Method and candidate-panel reference only]
```

## 3. ML workflow and leakage barriers

```mermaid
flowchart TD
  A[Approved real data and dictionary audit] --> B[Prespecified endpoint landmark horizon and cohort]
  B --> C[Patient center and time partition]
  C --> D[Outer development split]
  D --> E[Inner fold preprocessing selection and tuning]
  E --> F[OOF base predictions and optional fusion]
  F --> G[Development-only calibration]
  G --> H[Frozen full prediction function]
  H --> I[Untouched outer or external validation]
  I --> J[Discrimination calibration net benefit uncertainty]
  J --> K[Silent prospective study and only then impact evaluation]
```

Holdout labels never feed preprocessing/tuning/calibration. Actual nesting may require additional internal resampling for fusion/model selection. Source: [Study_Design](Study_Design.md).

## 4. Fusion alternatives

```mermaid
flowchart LR
  A[Matched modality blocks] --> B[Early concatenation and regularized model]
  A --> C[Intermediate training-fitted block representations]
  A --> D[Separate base models with OOF predictions]
  C --> E[Small joint prediction head if data support it]
  D --> F[Regularized availability-aware late fusion]
  B --> G[Final calibration and validation]
  E --> G
  F --> G
```

None can learn within-person fusion from separate unpaired cohorts. Source: [Multiomics_Fusion](Multiomics_Fusion.md).

## 5. Risk-output pipeline

```mermaid
flowchart LR
  A[Observed usable pre-landmark data] --> B[Versioned validated preprocessing]
  B --> C[Frozen model and calibrator]
  C --> D[Endpoint and horizon-specific risk]
  D --> E[Uncertainty population validity and missing-pattern flags]
  E --> F[Research report no automatic treatment]
```

## 6. XAI versus orthogonal biology

```mermaid
flowchart TD
  F[Actual calibrated prediction function] --> X[Scale-checked model explanation]
  X --> G[Classical lectin alternative terminal shared associations]
  G --> A[Exploratory attribution report]
  O[Independent activation assays EV topology biopsy and DSA context] --> V[Blinded biological validation]
  A --> V
  V --> U[Concordant discordant or unresolved segment evidence]
  U --> R[Research interpretation only]
  Q[miRNA target perturbation and rescue] --> M[Mechanistic evidence under experimental assumptions]
  M --> R
```

Predictive attribution, activation, causality and therapeutic evidence remain separate. Source: [Explainable_AI](Explainable_AI.md).
