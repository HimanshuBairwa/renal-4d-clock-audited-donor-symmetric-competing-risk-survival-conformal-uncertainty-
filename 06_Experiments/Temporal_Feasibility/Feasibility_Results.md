# Experiments run: can we recover a missing visit without confusing it with a forecast?

**29 November 2026.** These are project-computed feasibility results. The public urine experiment predicts a held-out **assay profile**, not a clinical event. The registry experiment predicts a **form date**, not physiology. The rank calculation uses exact mathematics, not patient data. No clinical classifier, treatment rule or external validation is implied.

## 1. Real molecular reconstruction: the result worth pursuing

**Source and attribution:** Ihsan Yozgat, Ulkem Cakır, Muhittin Abdulkadir Serdar, Sevgi Sahin, Osman Ugur Sezerman, Emirhan Nemutlu, Ahmet Tarik Baykal and Mustafa Serteser. [Original renal-transplant metabolomics paper](https://doi.org/10.1080/0886022X.2023.2300736); [original Figshare v1 supplementary workbook](https://doi.org/10.6084/m9.figshare.24988658.v1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We transformed the published assay values into within-specimen relative profiles and calculated masked-visit errors. These analyses and interpretations are ours, not the authors'. This is a Turkish study; no US transplant cases were added to a clinical model. Public workbook processed in memory; no clinical rows, individual keys, dates or raw workbook redistributed.

The paper compared groups defined by **12-month creatinine**, not survival to graft failure. We did **not** use those groups, try to derive them from identifiers, reproduce the authors' ROC curves or join this data to STAR. The original paper describes TIC-based normalization and limitations including small sample size and nonstandardized dietary/fasting conditions. The fraction representation used here does not recover absolute urine concentrations, excretion rates, identified metabolites or EV-specific cargo.

**Data verified in the workbook:** 501 sample columns; 61 distinct anonymous participant tokens; 2,901 aligned feature rows. There are 257 first-week day-tagged columns from 60 participants. Unique people available at nominal days 1–7: 26, 25, 39, 44, 52, 46, 20. The locked time-label-only selection rule chose **days 4, 5 and 6**, present together for **33 people**, or 54.1% of the workbook's 61. These 99 selected spectra needed no replicate collapsing; selected entries were finite, nonnegative, with no cached formulas. The other 244 columns were not used to increase this denominator. It is a complete-triplet subset, not a representative clinical surveillance cohort.

**Metric:** total variation (TV) distance between a held-out relative spectrum and its reconstruction, `0.5 × sum(abs(observed − predicted fractions))`. Zero is exact; smaller is better. The independent unit for the summaries is one participant. The 2,901 feature rows are **not** independent patients. [Primary protocol](Molecular_Probe_Protocol.md) was saved after structural inspection but before calculating results.

| Task | Inputs/method | Mean TV ↓ | Median TV | Lower loss than carry-forward |
|---|---|---:|---:|---:|
| Hidden day 5 | Same person's day 4 carried forward | .31857 | .31744 | Reference |
| Hidden day 5 | Other participants' day-5 mean | .43974 | .41156 | 1/33 |
| Hidden day 5 | Day 4 + average day-4→5 change in others | .32024 | .31720 | 19/33 |
| Hidden day 5 | **Same person's day 4 and day 6, interpolated** | **.25007** | **.23624** | **31/33** |
| Forecast day 6 | **Same person's day 5 carried forward** | **.28350** | **.27955** | Reference |
| Forecast day 6 | Other participants' day-6 mean | .45992 | .43847 | 0/33 |
| Forecast day 6 | Day 5 + average day-5→6 change in others | .29563 | .28760 | 5/33 |

The same-person, two-sided reconstruction reduced mean day-5 error by **.06850 TV (21.5% relative)** versus carry-forward. Day 6 is a legitimate input to retrospective recovery of day 5. It is **unavailable at day 5 in a forecasting system**. The simple canonical-shift analogy did not improve mean error at either target; at day 5 the count of individual wins and the mean even favored different methods. This is why we retained the loss magnitude, not just a win tally. The cross-person reference uses other participants' data at the same nominal time; it is leave-one-person-out, not temporal or external validation.

### Stress checks (post hoc, separately specified)

[Figure: paired changes in reconstruction and forecast error](../../07_Results/Figures/Temporal_Paired_Error.svg). The table below is its text equivalent and additionally includes the wrong-person control.

The [addendum](Sensitivity_Addendum.md) fixed these additional comparisons after seeing the primary result but before running them. The primary analysis and cohort counts reproduced exactly from the public source before these checks ran.

| Stress check | Mean TV | Paired change vs carry | Conditional 95% bootstrap interval for mean change |
|---|---:|---:|---|
| True same-person two-sided interpolation, day 5 | .25007 | −.06850 | [−.09018, −.04544] |
| Wrong-person day-6 anchor averaged over all other people, day 5 | .37677 | +.05820 | Not computed; reference subjects are shared |
| Average the person's two past profiles, forecast day 6 | .30113 | +.01764 | [.00094, .03542] |
| Extrapolate the person's recent slope, forecast day 6 | .36610 | +.08260 | [.06545, .10079] |

Assigning same-nominal-day but wrong-person future spectra removed the advantage. Each of 33 people received one averaged mismatch loss; we did not pretend the 33×32 swaps were independent validation cases. Under **Hellinger** loss, the same-person interpolation also helped (paired change −.06176, interval [−.08265, −.03845]); extrapolation also worsened (+.09540, [.07759, .11279]). For averaging past profiles the Hellinger interval included zero. Intervals used 10,000 participant resamples, fixed seed 20261129. They are conditional on the selected cohort, triplet, features and processing. No adjustments for multiple comparisons or external population inference.

**Interpretation:** there is real within-person temporal structure in these observed relative profiles, but some may be stable person-specific, processing or batch structure. Accurate interpolation does not establish a continuous latent disease trajectory, prospective risk, or a complement mechanism. Carry-forward was the best *mean-TV future-blind forecast among these tested rules* for day 6. No claim about all possible predictors, all follow-up times, another laboratory, or a clinical endpoint.

## 2. The local STAR file measures a different clock

The digest-verified `002` kidney malignancy follow-up input was streamed in place. Used only the registration key and status date. Of 4,882,988 rows and 596,670 distinct episode keys, **168,217 rows repeated a calendar date within a key**, leaving 4,714,771 distinct key-date observations. **350,130 keys (58.68%)** had at least six distinct dates; 246,540 did not. Exactly one masked penultimate and one last target per eligible key. Same-day multiplicity does not certify duplicate clinical encounters, and a key need not represent a unique recipient.

| Rule | Penultimate form: mean / median absolute error (days) | Within 30 days | Final form: mean / median absolute error (days) | Within 30 days |
|---|---:|---:|---:|---:|
| Previous date + 365 days | **97.87 / 47** | **40.0%** | **179.59 / 110** | **25.9%** |
| Repeat last interval | 148.45 / 83 | 25.8% | 213.74 / 138 | 18.9% |
| Median of last three intervals | 114.30 / 62 | 31.9% | 187.80 / 122 | 21.6% |
| Midpoint of previous and following dates | 106.87 / 69 | 30.3% | Not possible | — |

The annual rule won on mean error here, even against a two-sided midpoint for the interior target. Extra future information does not guarantee that *a particular interpolation rule* uses it well. Final-form errors were larger, even among these long-followed keys. Conditioning on a known last/penultimate form is retrospective selection; the scan cannot identify the cause of the error difference (terminal events, administrative censoring, practice patterns or others). This is not prediction of the next clinical appointment, absence of a missing visit, physiology or individual graft failure. No individual dates were output. [Original lock](Probe_Protocol.md).

## 3. What can four latent complement coordinates mean?

In an idealized linear sensitivity matrix with four columns (classical, lectin, alternative-associated, terminal) and three shared/downstream observations, the distinct direction `(1,−1,0,0)` is invisible. Exact rational arithmetic yielded:

| Idealized design | Rank out of four |
|---|---:|
| Shared C4-processing, common/amplified and terminal measurements | 3 |
| Same rows at six visits with identity dynamics | 3 |
| Add a duplicate shared assay | 3 |
| Add an independently specific ideal classical observation | 4 |
| Two visits with **known, distinct** classical/lectin kinetics in the example | 4 |

A nearly shared assay can give full rank but very poor precision. If the added observation is `C+(1−ε)L`, subtract it from `C+L` and divide by ε to recover L. If each readout has absolute error ≤δ, the worst-case L error is ≤`2δ/|ε|`, i.e. **2δ, 20δ, 200δ** at ε=1, .1, .01. These coefficients are mathematical illustrations, not sensitivity estimates for real reagents. They explain why 'more longitudinal data' and 'one additional protein' are not sufficient evidence of biochemical localization. See the [research design](../../08_Documentation/Temporal_Reconstruction_and_Data_Sufficiency.md) for limits and proposed independent calibration.

## Raw-result provenance and reproduction

| Artifact | Role |
|---|---|
| [clock_and_rank_probes.py](clock_and_rank_probes.py) / [aggregate JSON](clock_rank_results.json) | Offline full-input date scan, exact rational rank and arithmetic guards |
| [molecular_profile_probe.py](molecular_profile_probe.py) / [aggregate JSON](molecular_results.json) | Primary CC BY workbook analysis; verifies immutable source SHA-256 |
| [sensitivity_probe.py](sensitivity_probe.py) / [aggregate JSON](sensitivity_results.json) | Exact primary reproduction plus explicitly post hoc comparisons |

Environment used: Python 3.11.3, NumPy 1.26.4, defusedxml 0.7.1. No new dependencies installed. No third-party code from the downloaded XLSX or ZIP was run. The scripts read from memory/the approved source, do not extract files and print only aggregates. XLSX SHA-256: `61fb33da960530160599aa298ac02761e73d99baa72e11805bd11009a74703f1`. For reproduction in a trusted working directory, with approved access:

```bash
python -I -B "06_Experiments/Temporal_Feasibility/clock_and_rank_probes.py" check
python -I -B "06_Experiments/Temporal_Feasibility/clock_and_rank_probes.py" rank
python -I -B "06_Experiments/Temporal_Feasibility/clock_and_rank_probes.py" clock "C:/Users/kamle/Downloads/OPTN_STAR_CSV-20261129T043058Z-1-002.zip"
python -I -B "06_Experiments/Temporal_Feasibility/molecular_profile_probe.py" --check-only
python -I -B "06_Experiments/Temporal_Feasibility/molecular_profile_probe.py"
python -I -B "06_Experiments/Temporal_Feasibility/sensitivity_probe.py"
```

Last two commands access only the versioned public Figshare workbook; alternatively pass `--local-public-xlsx <authorized path>` with matching checksum. Do not rerun registry scans for routine session resume. Tests of arithmetic, chronology and additivity are software checks, not patient-safety validation. Nothing here is a SOTA comparison or a calibrated clinical result.
