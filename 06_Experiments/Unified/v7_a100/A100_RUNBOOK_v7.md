# Renal-4D execution runbook (v7 runner, Phase 3 protocol)

These commands run retrospective research, not clinical validation. The [Phase-3 specification](../V8_RENAL_SPEC.md) defines the endpoints and decisions. The prior v7 public receipt and publication stay unchanged. **[PENDING A100 EXECUTION]**

## Windows setup and offline verification

```powershell
Set-Location 'C:\Users\kamle\OneDrive\Desktop\BTP PROJECT'
$py = 'C:\Users\kamle\research-project\.venv\Scripts\python.exe'
$torch = 'C:\Users\kamle\Videos\New folder (2)\python.exe'
$run = '06_Experiments/Unified/v7_a100/run_v7.py'
$publish = '06_Experiments/Unified/v7_a100/v7_publish.py'
$probes = '06_Experiments/Unified/v7_a100/ICMR_Phase3_Probes_2026-12-04.py'
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
Remove-Item Env:V7_TORCH_PYTHON -ErrorAction SilentlyContinue
$env:V7_REQUIRE_TORCH = $env:V6_REQUIRE_TORCH = '0'
& $py -I -B -c 'import sys; sys.path.insert(0, "05_Implementation"); from v7_sota.release import verify_frozen; print(verify_frozen())'
& $py -I -B -m pytest -q -p no:cacheprovider 05_Implementation
if ($LASTEXITCODE -ne 0) { throw 'Scientific suite did not pass' }
$env:V7_REQUIRE_TORCH = $env:V6_REQUIRE_TORCH = '1'
& $torch -I -B -m pytest -q -p no:cacheprovider 05_Implementation/test_v8_renal.py 05_Implementation/test_v7_sota.py 05_Implementation/test_v7_nested_phase2.py
if ($LASTEXITCODE -ne 0) { throw 'Torch suite did not pass' }
& $torch -I -B $run --mode smoke
if ($LASTEXITCODE -ne 0) { throw 'CPU smoke failed' }
& $torch -I -B $probes verify
if ($LASTEXITCODE -ne 0) { throw 'Renal-4D arithmetic probe failed' }
```

The first suite deliberately skips tests requiring the companion runtime. The smoke check verifies a same-batch replay, checkpoint continuation and finite-difference tolerances on synthetic data; the offline probe verifies the rate conversion, spline partition and UAE recorded-month atom. Neither check admits STAR data or verifies CUDA.

## Public kidney-only CPU benchmark

```powershell
$stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')
$public = Join-Path $env:TEMP "renal4d-$stamp"
$receipt = Join-Path $public 'results_cpu_v8_kidney.json'
$uci = 'C:\Users\kamle\research-project\data\ckd_extract\Chronic_Kidney_Disease\chronic_kidney_disease_full.arff'
& $py -I -B $run --mode pilot --public-only --kidney-only --uci-archive $uci --results $receipt
$benchExit = $LASTEXITCODE
if (-not (Test-Path -LiteralPath $receipt)) { throw 'No public receipt was written' }
& $py -I -B $publish --public $receipt --out-dir $public
if ($LASTEXITCODE -ne 0) { throw 'Staging reports failed' }
```

Exit 2 means an incomplete full benchmark. Exit 3 means the full run was measured but a hard gate did not pass. Examine `V8_METRICS.md`, `V8_GATES.md` and the JSON in the staging folder. A targeted `--cohort` run is never a full passing receipt. Only a complete all-pass kidney receipt with the current code/protocol digests may use `v7_publish.py --public $receipt --promote`; it creates the new synced `v8_publication` directory and does not overwrite historical v7. This is artifact promotion only. No benchmark receipt establishes prospective performance. Run Gut, Oral and both Yozgat clocks with `--mode pilot --public-only --legacy-appendix` in separate staging, if needed.

## Restricted Windows execution (sequential only)

Use only approved local storage. The Windows runner checks the native available physical memory before opening private inputs. Do not attempt private execution below the locked 2,228,224 KiB requirement (2 GiB plus a 128 MiB reserve); aim for at least 2.2 GiB. Release only scratch/processes owned by the task. Do not reduce the guard, change the candidate grid, or shorten the loop and call it a complete pilot.

```powershell
$free = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory
if ($free -lt 2228224) { throw "Private execution blocked: $free KiB available; 2228224 KiB required" }
$private = Join-Path $HOME 'pan_optn_private_work/v7-sota'
$cache = Join-Path $HOME 'pan_optn_private_work/v6-audit-upgrade/star'
$parts = @(1..4 | ForEach-Object { Join-Path $HOME ('Downloads\OPTN_STAR_CSV-20261201T051606Z-1-00{0}.zip' -f $_) })
$audit = Join-Path $HOME 'Downloads\Transplant_Research_Audit_Complete_Package.zip'
$stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')
$locked = @('--no-public','--v6-cache',$cache,'--audit-zip',$audit,'--star-archives') + $parts
$auditDir = Join-Path $private "$stamp-audit"
$strict = Join-Path $private "$stamp-strict"
$ablation = Join-Path $private "$stamp-ablation"
$clock = Join-Path $private "$stamp-clock"
& $torch -I -B $run --mode audit --renal-only --work-dir $auditDir @locked
if ($LASTEXITCODE -ne 0) { throw 'STOP: admission audit failed' }
& $torch -I -B $run --mode pilot --device cpu --renal-only --torch-budget 96 --work-dir $strict @locked
if ($LASTEXITCODE -ne 0) { throw 'STOP: strict CPU pilot failed' }
& $torch -I -B $run --mode pilot --device cpu --aux-ablation --work-dir $ablation @locked
if ($LASTEXITCODE -ne 0) { throw 'STOP: auxiliary ablation failed' }
& $torch -I -B $run --mode pilot --device cpu --renal-only --clock-sensitivity --work-dir $clock @locked
if ($LASTEXITCODE -ne 0) { throw 'STOP: date-proxy sensitivity failed' }
& $py -I -B $publish --registry-cpu (Join-Path $strict 'results_cpu_registry_v8.json') --allow-partial-registry
& $py -I -B $publish --aux-ablation (Join-Path $ablation 'v8_aux_ablation.json')
& $py -I -B $publish --registry-cpu (Join-Path $clock 'results_cpu_registry_v8.json') --allow-partial-registry
```

Each launch uses a fresh run directory and rechecks RAM. An admission-only audit cannot be published as a fit. A partial private report is explicitly watermarked and stays private. Inspect any failed gate on the workstation only. A clock mapping may override only registered fields and must reside inside the same approved run directory; dates that do not establish clinical availability cannot be promoted into the strict lane.

## Accelerator and manuscript

**[PENDING A100 EXECUTION]** Run only on an institution-approved Linux A100 80 GB host with authorized, local input archives and a read-only frozen v6 cache that contains the full-study views. Do not transfer restricted artifacts to an unapproved service. Use a vetted CUDA-enabled PyTorch environment with native BF16, the scientific dependencies, `matplotlib` and `pypdf`. For rendering, install `chromium`, `google-chrome` or `microsoft-edge` on `PATH` and run as a non-root user with the browser sandbox enabled. No browser profile is retained.

From the project root on that host, set `A100_PYTHON`, `PAN_OPTN_WORK`, `A100_V6_CACHE`, `A100_AUDIT_ZIP`, and `A100_STAR_ZIP_1` through `A100_STAR_ZIP_4` to the approved local paths. `PAN_OPTN_WORK` is the parent of `v7-sota/`. Then run:

```bash
launch=06_Experiments/Unified/v7_a100/launch_a100_renal.sh
export A100_RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
bash "$launch" check   # synthetic only; no registry inputs
bash "$launch" train   # only after check exits 0; fresh private run directory
bash "$launch" render  # only after train exits 0; same ID and executable bytes
```

The launcher sets all four numerical thread pools to one and sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` **before** importing Torch. Its training and rendering invocations are:

```bash
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
suite=06_Experiments/Unified/v7_a100
work="$PAN_OPTN_WORK/v7-sota/$A100_RUN_ID"
"$A100_PYTHON" -I -B "$suite/run_v7.py" --mode train_a100 --device cuda --bf16 --seeds 5 --no-public --renal-only \
    --work-dir "$work" --v6-cache "$A100_V6_CACHE" --audit-zip "$A100_AUDIT_ZIP" \
    --star-archives "$A100_STAR_ZIP_1" "$A100_STAR_ZIP_2" "$A100_STAR_ZIP_3" "$A100_STAR_ZIP_4"
"$A100_PYTHON" -I -B "$suite/v8_publication_suite.py" render-a100 --approved-run "$work"
```

This A100 route is renal-only; `--aux-ablation` remains a separate strict-clock CPU pilot. The A100 F7 mate statistics can be measured independently of arm contrasts; the latter stay pending. The renderer reads only the finalized `results_a100_v8.json` aggregate, verifies executable/protocol/frozen hashes, five registered seeds and observed native BF16/A100 preflight fields, and stages F6–F10 PNG/SVG, Markdown/HTML/TeX tables and an A4 PDF atomically into `private-render/`. If primary renal cohorts are measured but ancillary studies are blocked, their missing results and the partial receipt status stay explicit. F10 labels host RSS as **whole-run** process RSS, not VRAM or CPU worker-memory acceptance. Neither CPU preflight nor fixture-based receipt rendering establishes a real A100 pass.

### Deterministic op audit and target-host checks

- The exclusive CIF prefix uses a short triangular mask and FP32 reductions (FP64 for double probes), with autocast disabled for the hazard-to-CIF conversion. This avoids both floating CUDA `cumsum` and a TF32/BF16 matrix product. Rate and state evaluation still use the registered spline and time grid.
- The stem, GRU/attention and TabM paths use linear/contracted products, normalization, pointwise activations and reductions. Supported cuBLAS workspace configuration is required for deterministic CUDA products. CUDA `index_copy_`/advanced-indexing and gather backward take the deterministic implementations under the PyTorch flag. `FamilyResidual` indexes each present row once per stem; absent stems retain `grad=None`, so AdamW does not decay them. The integer task `unique` in the horizon penalty sorts nondifferentiable labels, and does not accumulate floating gradients. Horizon weighting, censor masks and per-task denominators are unchanged.
- Dependence uses FP64 tiled distances and non-reentrant rematerialization; the [Torch 2.12 direct CUDA `cdist` implementation](https://github.com/pytorch/pytorch/blob/v2.12.0/aten/src/ATen/native/cuda/DistanceKernel.cu) reduces a temporary buffer rather than atomically accumulating into the input gradient. Histories use stable ordering/masks; categorical and pair gather operations run under the same [deterministic flag](https://docs.pytorch.org/docs/2.12/generated/torch.use_deterministic_algorithms.html). PLE initialization/spline basis evaluation on the host and checkpoint I/O are outside CUDA autocast.
- On the A100 host, run `V7_REQUIRE_TORCH=1 "$A100_PYTHON" -I -B -m pytest -q -p no:cacheprovider 05_Implementation/test_v8_1_deterministic.py` with the same thread and cuBLAS environment; check that the CUDA parity cases execute. Then run `check` above: it exercises the registered periodic/FamilyResidual, attention, PLE/TabM, clamped spline, both CIF losses, FP64 dependence, BF16 forward/backward and AdamW step, native allocator retry and exact checkpoint continuation. Abort before training if any check fails. Keep the measured receipts private.

If a TeX installation is available, run `latexmk -pdf -interaction=nonstopmode -halt-on-error Manuscript_Renal4D_Final.tex` from `08_Documentation`. It reads only the public tables and figures from `Final`. For Overleaf, use the public ZIP and set `Manuscript_Renal4D_Final.tex` as the main document.

## Final v8.1 public staging and verification

From the Windows setup above, use the scientific environment and a fresh public scratch directory:

```powershell
$env:V7_REQUIRE_TORCH = $env:V6_REQUIRE_TORCH = '0'
Remove-Item Env:V7_TORCH_PYTHON -ErrorAction SilentlyContinue
$stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')
$public = Join-Path $env:TEMP "renal4d-v81-$stamp"
$proof = Join-Path $public 'proof'
$receipt = Join-Path $public 'results_cpu_v8_kidney.json'
$uci = 'C:\Users\kamle\research-project\data\ckd_extract\Chronic_Kidney_Disease\chronic_kidney_disease_full.arff'
$suite = '06_Experiments/Unified/v7_a100/v8_publication_suite.py'
& $py -I -B $run --mode pilot --public-only --kidney-only --protocol v8.1 --uci-archive $uci --results $receipt
if ($LASTEXITCODE -ne 3) { throw 'Expected a completed staging-only replay (exit 3); inspect the public receipt' }
& $py -I -B $suite stage-public --receipt $receipt --staging-dir $proof
if ($LASTEXITCODE -ne 0) { throw 'Staging failed' }
& $py -I -B $suite print --staging-dir $proof
if ($LASTEXITCODE -ne 0) { throw 'Edge print failed' }
& $py -I -B $suite verify-print --staging-dir $proof
if ($LASTEXITCODE -ne 0) { throw 'Print verification failed' }
```

Use [Final](../../../07_Results/Renal4D_v8_1_Dec8/Final/) as the verified public record. On retry, stage in a fresh directory. Verify the receipt, figure hashes and print proof before deliberately replacing `Final`, and preserve the previous public record separately. Do not copy browser profiles, caches or logs from scratch, or edit Phase 2C or the historical receipt. The replay is **14/15, NO-GO - staging only**; the failing `G_UAE_MONDRIAN` remains separate from the rank diagnostics. The [specification](../V8_RENAL_SPEC.md#final-v81-public-release-record) lists the full manifest digests.

- Bundle SHA-256: `329446174f4cec7741e33b5121d96374a9026d6c51c9fa8b12fd35c4c7376eb2`
- Protocol SHA-256: `8f7b82bdeeb7722c5a02566ab911505744c3e0ab0ddb430dee8c9e3e3b2c0a89`
- Receipt SHA-256: `b0c953eb4185f9172838d1bbc1a796f740924d58d209acfc8a439c1798272679`
- Staging manifest SHA-256: `3d024d05164d2154506180ee4628f2f879adbf5bc484215f6f84ed85995dba99`
- Edge proof SHA-256: `b2d25d74d0ffdcd3520fc5f4cc965498ff5ce6672c48fee33671ec3975e0c352`
- Print verification SHA-256: `bde11ca176cca7e5ea88eb1c22bc869489fd8afdbcc0f22aee5febe9d36ba42d`
- Generated tables SHA-256: `9e391cc17493cd1b8de9566f0fc37056359b6e4a960c7466b737affd19ec67f3`
- Overleaf ZIP SHA-256: `67078a8b43c925c0143a3b873ae5be69a2bc924fb3a4d8f81146b1951f877cc7`

For the final Torch gate, set `V7_REQUIRE_TORCH=1` and run the v7/v8 files below; `05_Implementation` is the full tree if all companion dependencies are present. Run the full scientific suite, smoke and arithmetic probe as in the Windows setup.

```powershell
$env:V7_REQUIRE_TORCH = $env:V6_REQUIRE_TORCH = '1'
$files = @('test_v8_1_renal.py','test_v8_renal.py','test_v7_sota.py','test_v7_nested_phase2.py',
           'test_v8_1_audit_shards.py','test_v8_1_fold_kernels.py','test_v8_1_private_render.py',
           'test_v8_1_stage_io.py','test_v8_1_deterministic.py') |
  ForEach-Object { Join-Path '05_Implementation' $_ }
& $torch -I -B -m pytest -q -p no:cacheprovider @files
if ($LASTEXITCODE -ne 0) { throw 'Final Torch suite did not pass' }
```

Use the timestamped Windows launcher on approved local storage for the current split-worker sequence. Its `all` case runs preflight, audit, primary, counterfactuals and publish strictly serially. Exit 4 below the host floor is a stop, not a `G_MEMORY` pass. A retry verifies and skips completed receipts. The renderer commits `private-render/` only after it verifies the PDF, so an ordinary print failure is retryable. Inspect any pre-existing legacy output or lock left by an interrupted process locally; never overwrite a committed report. Keep all registry outputs and logs outside the synced project.

## Historical Phase 2C split-worker checkpoint

The [Phase 2C public bundle](../../../07_Results/Renal4D_v8_1_Dec8/Phase2C) is `fefea69c779058cbaf52dcf227393366f832923c54ca008c54603b08539a4bbc` (SHA-256). That replay was **14/15, NO-GO for promotion**. `G_UAE_MONDRIAN` was the failing gate. **STAR did not launch**; every private gate was pending, including `G_MEMORY`. No real private report was rendered. **[PENDING A100 EXECUTION]**

Use the designated Torch interpreter for the private CPU sequence, with `-I -B` and all four registered numerical pool environment variables set to 1. Preflight with `run_v8_workers.py --preflight-only --work-dir <fresh approved UTC run>` before any audit. Exit 4 below 2,228,224 KiB is a clean stop, not a memory pass. The local resume script in the approved run directory retains machine-specific input paths outside the synced project.

After preflight, launch `--stages audit` once with the four archive arguments, audit ZIP and frozen cache. Supply no raw paths to later stages. `--stages fit score renal-eval` expands to independent fit and score children for folds 0–4, a score merge, and ancillary evaluation. `--fold N --stages fit score` targets one fold without merging. The explicit `--clock-sensitivity` choice must match audit admission; it never changes strict fits. Optional `--all-arms` jobs and paired contrasts follow primary scoring. Render guarded, verified aggregates with `--stages publish` only; every output stays under the approved run. A blocked optional arm must not be reported as measured. The separate 1,100 MiB acceptance ceiling and 1.5 GiB hard stop are unchanged.
