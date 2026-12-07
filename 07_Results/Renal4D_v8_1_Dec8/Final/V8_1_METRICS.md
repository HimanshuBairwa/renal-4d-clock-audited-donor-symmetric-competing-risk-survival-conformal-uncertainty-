# Renal-4D Final v8.1 retrospective staging

**Public retrospective evidence only.** The decision below is recomputed from the locked thresholds and the staged receipt bytes; no private or STAR result is included.

**14 of 15 locked gates pass -> NO-GO - staging only**

## Table I. Public cohorts

| Cohort | Source SHA-256 | People / rows | Specimens |
| --- | --- | --- | --- |
| GSE131179 | `16ff557f2f9c` | 34 | 34 |
| GSE230858 | `d9ac918bf5a4` | 108 | 108 |
| GSE275824 | `ac3c25b6f51e` | 22 | 61 |
| UAE | `cdc0e0092934` | 485 | -- |
| UCI_CKD | `a5ea96369b85` | 400 | -- |

UCI CKD counts cross-sectional rows, not people. A dash means not reported.

## Table II. Molecular point scores (matched specimens)

| Accession | AUROC v6 | AUROC v8.1 | Brier v6 | Brier v8.1 | Log v6 | Log v8.1 |
| --- | --- | --- | --- | --- | --- | --- |
| GSE131179 | 0.927083 | 0.972222 | 0.116181 | 0.073532 | 0.356459 | 0.251328 |
| GSE230858 | 0.780208 | 0.797569 | 0.183313 | 0.175454 | 0.557285 | 0.535432 |
| GSE275824 | 0.766150 | 0.777778 | 0.165529 | 0.157623 | 0.497574 | 0.482264 |

## Table III. UAE at 60 elapsed months

Paired Brier difference -0.002031, 95% interval [-0.003607015747994971, -0.0005132549416331104]; registered margin 0.002.

Paired AUROC difference +0.007870, 95% interval [-0.003294681484862777, 0.018280855280359325].

Both registered non-inferiority margins were met.

## Table IV. UCI canonical control (inner audit; not a benchmark)

| Feature group | AUROC | Brier | Label-set coverage |
| --- | --- | --- | --- |
| Clinical only | 0.8669 | 0.1363 | 0.9251 |
| Clinical + sc/al | 0.9553 | 0.0808 | 0.9251 |
| Full | 0.9918 | 0.0210 | 0.9026 |

## Table V. Locked gate rows

| Gate | Status | Observed | Threshold |
| --- | --- | --- | --- |
| G_DIAG_GSE131179_AUC | PASS | 0.972222222222 | 0.9688 |
| G_DIAG_GSE131179_BRIER | PASS | 0.0735318660782 | 0.0791 |
| G_DIAG_GSE131179_LOGLOSS | PASS | 0.251327659391 | 0.37645868647910513 |
| G_DIAG_GSE230858_AUC | PASS | 0.797569444444 | 0.7752083333333333 |
| G_DIAG_GSE230858_BRIER | PASS | 0.175453530755 | 0.18831270061787544 |
| G_DIAG_GSE230858_LOGLOSS | PASS | 0.535432404938 | 0.5772850033312553 |
| G_DIAG_GSE275824_AUC | PASS | 0.777777777778 | 0.7611498708010336 |
| G_DIAG_GSE275824_BRIER | PASS | 0.1576231185 | 0.17052917924101205 |
| G_DIAG_GSE275824_LOGLOSS | PASS | 0.482264335733 | 0.5175743093860323 |
| G_FROZEN | PASS | 120 | 120 |
| G_QUARANTINE | PASS | -- | -- |
| G_UAE_AUC_NONINF | PASS | -- | -- |
| G_UAE_BRIER_NONINF | PASS | -- | 0.002 |
| G_UAE_MONDRIAN | FAIL | 2 | 0 |
| G_UCI_CONTROL | PASS | -- | -- |

Feasible coverage numbers describe censoring support, not confidence intervals. The UAE and UCI cohorts are native-CKD controls. No claim of superiority or clinical utility follows from this bundle.