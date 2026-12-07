# Pan-OPTN v7 public CPU evidence

Receipt: **completed**; 9 measured cohorts.

Private registry results are not included.

**[A100 EXECUTION PENDING]**

## Person-macro forecast error (total variation)

| Cohort | v4 | v6 | v7 |
| --- | --- | --- | --- |
| Gut | 0.696398 | 0.686973 | 0.691306 |
| Oral | 0.547974 | 0.547565 | 0.547675 |
| Yozgat_phase | 0.390557 | 0.390669 | 0.399097 |
| Yozgat_week | 0.386990 | 0.388116 | 0.394022 |

## Matched day 5 to day 6 forecast error

| Cohort | v4 TV | v6 TV | v7 TV | v7−v6 95% CI |
| --- | --- | --- | --- | --- |
| Yozgat_phase | 0.287633 | 0.286795 | 0.335046 | (0.03283698617496551, 0.06815022989495609) |
| Yozgat_week | 0.286918 | 0.287087 | 0.342835 | (0.03561760790471827, 0.07627622391427855) |

## Paired all-ordered TV differences

| Cohort | v7−v4 95% CI | v7−v6 95% CI |
| --- | --- | --- |
| Gut | (-0.014239303707832569, 0.0033417380205893873) | (0.000578486831111279, 0.00882494441789273) |
| Oral | (-0.005671986083032538, 0.006547798779166926) | (-0.005876336671978923, 0.007073502027028253) |
| Yozgat_phase | (0.003371836132740269, 0.01308932034827485) | (0.0035397037611404783, 0.01294862706576148) |
| Yozgat_week | (0.0022556575180699076, 0.011687318871987847) | (0.001446061840534365, 0.010639752862203814) |

## Simultaneous composition coverage and envelope radii

| Cohort | Radius | Exact | Envelope |
| --- | --- | --- | --- |
| Gut | 0.997845 | 41/42 | 41/42 |
| Oral | 0.942515 | 51/53 | 51/53 |
| Yozgat_phase | 0.981384 | 59/61 | 61/61 |
| Yozgat_week | 0.982104 | 58/61 | 61/61 |

## Split rank versus empirical grouped coverage

| Cohort | Split r | Split n/N | Emp. r | Emp. n/N |
| --- | --- | --- | --- | --- |
| Gut | 0.960418 | 41/42 | 0.937140 | 39/42 |
| Oral | 0.937638 | 47/53 | 0.899901 | 48/53 |
| Yozgat_phase | 0.871508 | 55/61 | 0.851729 | 56/61 |
| Yozgat_week | 0.867325 | 54/61 | 0.863025 | 58/61 |

## Composition envelope diagnostics

| Cohort | Displacement | Uncapped cal. | At cap |
| --- | --- | --- | --- |
| Gut | 0.125693 | 0.753711 | 82/86 |
| Oral | 0.052961 | 0.633155 | 85/165 |
| Yozgat_phase | 0.136447 | 0.636524 | 1402/1855 |
| Yozgat_week | 0.167648 | 0.631119 | 1264/1845 |

## Composition time by stage (seconds)

| Cohort | Load | Fit | Score | v4/v6 |
| --- | --- | --- | --- | --- |
| Gut | 38.47 | 34.24 | 1.34 | 1.80 |
| Oral | 18.53 | 52.64 | 2.56 | 2.56 |
| Yozgat_phase | 15.33 | 1235.82 | 216.47 | 47.25 |
| Yozgat_week | 18.15 | 1371.53 | 365.28 | 59.33 |

## Composition memory accounting (decimal MB)

| Cohort | LOCO scalars | Accounted | Process peak |
| --- | --- | --- | --- |
| Gut | 0.049 | 4.843 | 324.9 |
| Oral | 0.104 | 4.923 | 324.9 |
| Yozgat_phase | 1.207 | 11.976 | 1382.4 |
| Yozgat_week | 1.207 | 11.605 | 1382.4 |

## Grouped diagnostic discrimination and v7 calibration error

| Accession | C=5 | v6 AUC | v7 AUC | v7 Brier |
| --- | --- | --- | --- | --- |
| GSE131179 | 0.633681 | 0.927083 | 0.965278 | 0.076924 |
| GSE230858 | 0.765625 | 0.780208 | 0.773958 | 0.186262 |
| GSE275824 | 0.692506 | 0.766150 | 0.698966 | 0.178651 |

## Component-weighted diagnostic log loss

| Accession | C=5 | v6 | v7 | Min. fit n |
| --- | --- | --- | --- | --- |
| GSE131179 | 4.062437 | 0.356459 | 0.258624 | 18 |
| GSE230858 | 0.579348 | 0.557285 | 0.574823 | 57 |
| GSE275824 | 0.536256 | 0.497574 | 0.536670 | 11 |

## Grouped diagnostic Brier score

| Accession | C=5 | v6 | v7 |
| --- | --- | --- | --- |
| GSE131179 | 0.292252 | 0.116181 | 0.076924 |
| GSE230858 | 0.188949 | 0.183313 | 0.186262 |
| GSE275824 | 0.180134 | 0.165529 | 0.178651 |

## Paired diagnostic differences versus v6

| Accession | AUROC 95% CI | Brier 95% CI | Log loss 95% CI |
| --- | --- | --- | --- |
| GSE131179 | (0.0, 0.10008771929824561) | (-0.07377314498583393, -0.01555072618089854) | (-0.1776648146594327, -0.03818111193383186) |
| GSE230858 | (-0.03195815224605929, 0.024590078325149842) | (-0.006795150717226466, 0.011782631547975349) | (-0.007695287813247897, 0.041899664751990584) |
| GSE275824 | (-0.1598899342345634, 0.01488861041492614) | (-0.001648444648866708, 0.031111648403127065) | (-0.0057722128043017264, 0.10521272403870872) |

## UAE restricted event time: distinct coverage lanes

| Lane | Width (mo.) | Logical lo | Logical hi | Joint lo | Joint hi | DR marginal | Cap-only rows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Coarsened split | 18.214433 | 0.913402 | 0.954639 | 0.913402 | 0.954639 | -- | 0 |
| Coarsened quantile | 15.670103 | 0.929897 | 0.981443 | 0.929897 | 0.981443 | -- | 229 |
| DR symmetric | 0.000000 | 0.845361 | 0.929897 | 0.845361 | 0.929897 | 0.925730 | 482 |
| DR asymmetric | 0.000000 | 0.845361 | 0.929897 | 0.845361 | 0.929897 | 0.925730 | 482 |
| DR lower only | 0.000000 | 0.845361 | 0.929897 | 0.845361 | 0.929897 | 0.926702 | 485 |
| DR predictive quantile | 0.000000 | 0.845361 | 0.929897 | 0.845361 | 0.929897 | 0.925730 | 482 |

## UAE 95% secondary coverage (same 60-month horizon)

| Lane | Width (mo.) | Logical lo | Logical hi | Joint lo | Joint hi | DR marginal | Cap-only rows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Coarsened split | 41.614433 | 0.956701 | 0.971134 | 0.956701 | 0.971134 | -- | 0 |
| Coarsened quantile | 26.507216 | 0.954639 | 0.991753 | 0.954639 | 0.991753 | -- | 0 |
| DR symmetric | 28.814433 | 0.929897 | 0.960825 | 0.929897 | 0.960825 | 0.959878 | 0 |
| DR asymmetric | 24.414433 | 0.917526 | 0.960825 | 0.917526 | 0.960825 | 0.959827 | 0 |
| DR lower only | 9.218557 | 0.896907 | 0.964948 | 0.896907 | 0.964948 | 0.963875 | 332 |
| DR predictive quantile | 26.754639 | 0.915464 | 0.973196 | 0.915464 | 0.973196 | 0.972004 | 236 |

## UAE lower bounds at the same 60-month horizon

| Method | Mean L (mo.) | Logical lo | Logical hi |
| --- | --- | --- | --- |
| v6 augmented | 58.935476 | 0.853608 | 0.931959 |
| v7 DR lower | 60.000000 | 0.845361 | 0.929897 |

## UAE estimated censor support

| DR lane | Supported | Full fallback | Rows |
| --- | --- | --- | --- |
| DR symmetric | 485 | 0 | 485 |
| DR asymmetric | 485 | 0 | 485 |
| DR lower only | 485 | 0 | 485 |
| DR predictive quantile | 485 | 0 | 485 |

## Public control AUROC

| Cohort | Ridge | Boost | v7 |
| --- | --- | --- | --- |
| UCI_CKD | 0.999813 | 0.999893 | -- |
| UAE at 60 mo. | 0.902216 | 0.889897 | 0.902750 |

## Unscored public cohorts

- **GSE142667:** missing verified specimen-to-recipient crosswalk
- **GSE75693:** missing verified specimen-to-recipient crosswalk
- **Serum:** no verified one-specimen-per-person statement or recipient crosswalk

Logical coverage bounds are not confidence intervals. The composition coverage unit is a person, not a visit. The empirical grouped lane has no finite-sample CV+ guarantee. Accounted LOCO workspace sums scalar buffers, one pair-chunk payload and the active atlas bank; it excludes common fit arrays and temporary NumPy scratch. Process peak is cumulative since interpreter start. See the JSON receipt for paired uncertainty, support, and exact timings.
