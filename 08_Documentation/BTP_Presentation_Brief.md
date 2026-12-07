# Renal-4D — BTP Presentation Brief

**Public-only hand-out.** This file may contain only numbers that already exist inside the public
`07_Results/Renal4D_v8_1_Dec8/Final/` bundle. It must never contain registry counts, pair counts,
schemas or any other private aggregate value. If you need the private evidence during the viva,
open the local dossier at the path given in the last section; nothing from it is copied here.

## What the project is

Renal-4D is a retrospective, pre-registered study of kidney risk across three linked clinical
contexts, evaluated with locked gates:

1. **Biopsy diagnosis** — molecular transplant-rejection cohorts (GSE131179, GSE230858, GSE275824).
2. **Native CKD** — the UAE kidney-failure cohort and the canonical UCI CKD control.
3. **Post-transplant competing risks** — cause-specific kidney and living-donor endpoints with
   recovery overlap sensitivity.

The public bundle `v8.1` is a **NO-GO / staging-only** result by the locked rules: **14 of 15**
locked gates pass, and the one failing gate is reported unchanged.

## Numbers you may quote (all from `Final/`)

| Item | Value |
| --- | --- |
| Locked public gates passed | **14 / 15** |
| Molecular cohort gate rows passed | **9 / 9** (AUROC, Brier, log-loss for three cohorts) |
| GSE131179 AUROC (v6 → v8.1) | 0.927083 → **0.972222** |
| GSE230858 AUROC (v6 → v8.1) | 0.780208 → **0.797569** |
| GSE275824 AUROC (v6 → v8.1) | 0.766150 → **0.777778** |
| UAE 60-month paired Brier delta vs Ridge | **−0.002031**, 95% CI [−0.003607, −0.000513], margin 0.002 |
| UAE 60-month paired AUROC delta vs Ridge | **+0.007870**, 95% CI [−0.003295, +0.018281] |
| Failing gate | `G_UAE_MONDRIAN` — 2 cap-only rows in the high-risk stratum (threshold 0) |
| Public bundle SHA-256 | `329446174f4cec7741e33b5121d96374a9026d6c51c9fa8b12fd35c4c7376eb2` |

The **exact-rank lower-band** construction is the v8.1 contribution that removes the legacy
cap-only rows (the legacy `2/122` becomes `0/485`). This is a public number and is safe to quote.

## Slide-by-slide flow for tomorrow

1. **Title and problem statement** — three clinical contexts, one locked protocol; why naive
   pooling of biopsy, CKD and transplant data is wrong.
2. **Architecture** — embed `F1_architecture.svg`. Point at the frozen v1–v6 comparator set
   (`120/120` verified files) and the single-coordinator worker design.
3. **Method contributions** — shared-donor exact cancellation; continuous clamped B-spline
   competing-risk likelihood; `E <= A < t0` event/availability clocks; Exact-Rank Mondrian and
   component-simultaneous CQR; memory-isolated workers.
4. **Public molecular results** — embed `F2_molecular_points.svg` and `F3_molecular_changes.svg`;
   quote Table II (the AUROC/Brier/log-loss table above).
5. **UAE native-CKD result** — embed `F4_uae_forest.svg` and `F5_uae_bands.svg`; explain the
   paired non-inferiority result and the one failing Mondrian stratum honestly.
6. **UCI control and masking stress** — embed `F6_uci_audit.svg`; state clearly that the masking
   row is a stress test, not a benchmark.
7. **Worker isolation** — embed `F7_worker_isolation.svg`; describe the per-worker memory ceiling
   and the sequential single-child design in the public synthetic audit.
8. **Registry aggregate evidence (local only)** — on the private machine, open
   `Renal4D_BTP_Defense_Brief.pdf` and present Section 3 directly from the screen. Do not copy
   any of its numbers into slides stored inside `BTP PROJECT`.
9. **Honest limitations** — one failing public gate; no accelerator run yet; non-primary clock
   sensitivity clearly labelled.
10. **Next step** — the registered A100 five-seed BF16 pipeline is preflight-verified only;
    GPU scaling is pending and no GPU metric exists yet.
11. **Q&A** — the viva answers are in Section 5 of the local dossier.

## Overleaf compilation

The public manuscript bundle is:

```
07_Results/Renal4D_v8_1_Dec8/Renal4D_Final_Overleaf_Public.zip
```

1. Upload the zip to Overleaf (**New Project → Upload Project**).
2. Set the main file to **`Manuscript_Renal4D_Final.tex`**.
3. Compile with **pdfLaTeX**; the bundle already contains `V8_1_METRICS.tex` and
   `F1_architecture.tex`, so no external figures are required.
4. If a compile error mentions a missing figure, re-check that the zip was uploaded as-is
   (it is self-contained and should not be unpacked and re-zipped by hand).

## Private defense dossier (local, unsynced, never commit)

The full dossier that also contains the registry aggregate evidence is generated outside OneDrive:

```
C:\Users\kamle\pan_optn_private_work\v7-sota\20261206T130339Z-final\defense-deck\Renal4D_BTP_Defense_Brief.pdf
```

It is produced by:

```
python 06_Experiments/Unified/v7_a100/build_defense_brief.py \
  --public-dir 07_Results/Renal4D_v8_1_Dec8/Final \
  --approved-run C:\Users\kamle\pan_optn_private_work\v7-sota\20261206T130339Z-final
```

The builder refuses to write anywhere except under the approved private run. Keep the dossier on
the local machine for the viva and never copy its registry numbers back into this repository.

## Reboot helper (for a fresh overnight pass, optional)

`C:\Users\kamle\run_star_after_reboot.ps1` points at
`C:/Users/kamle/pan_optn_private_work/v7-sota/20261206T173000Z-hardened/launch-star.sh`.
It requires an elevated PowerShell, frees background RAM, then runs a preflight and the full
staged worker sequence for the same locked public bundle (`32944617…`). Only run it if you want
a fresh pass tonight; the dossier above is built from the already-completed run.
