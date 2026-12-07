# Pan-OPTN v6 runbook

**Release state:** the four STAR source archives were located and their manifests/headers audited read-only. Automatic execution of the private STAR cache build was denied by the workstation's PII-handling policy. The registry pilots and full A100 path are **not validated**. Only run them on a workspace approved for these data under the relevant data-use and institutional requirements. Do not copy the archives or private caches to this OneDrive directory, a public artifact store, or a general GPU rental node. No A100 was used for the workstation results.

## A100: one launch command

Use a dedicated Python 3.11 environment on the approved Linux node; the existing Windows interpreters are not changed. In that environment run `python -m pip install -r 06_Experiments/Unified/v6_a100/requirements_v6_a100.txt` and install the target CUDA wheel with `python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128`. The v5 target was PyTorch 2.8.0 with CUDA 12.8; v6's CUDA runtime is not yet verified. The preflight requires an A100 80GB device supporting BF16. Export `STAR_DIR` as the directory with the four source ZIPs and auxiliary audit ZIP, and `PAN_OPTN_WORK` as a distinct mode-0700 working directory on approved private storage. From the project root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -I -B 06_Experiments/Unified/v6_a100/run_v6_a100.py \
  --mode train_a100 --device cuda --bf16 --seeds 5 --no-public \
  --star-archives "$STAR_DIR/OPTN_STAR_CSV-20261201T051606Z-1-001.zip" \
                  "$STAR_DIR/OPTN_STAR_CSV-20261201T051606Z-1-002.zip" \
                  "$STAR_DIR/OPTN_STAR_CSV-20261201T051606Z-1-003.zip" \
                  "$STAR_DIR/OPTN_STAR_CSV-20261201T051606Z-1-004.zip" \
  --audit-zip "$STAR_DIR/Transplant_Research_Audit_Complete_Package.zip" \
  --work-dir "$PAN_OPTN_WORK" --results "$PAN_OPTN_WORK/results_a100_v6.json"
```

The command verifies the v4 manifest and every member, tests CUDA FP64 kernels and a BF16 matrix multiply, recounts and indexes the data in place, then trains the neural heads serially over the same five component folds for five seeds. `--no-public` keeps the registry node offline; the independent public CPU analyses do not share outcomes or identifiers with the registry. Rerun the same command with unchanged sources and definitions to resume complete epochs. Select a fresh work directory for deliberately changed inputs or cache-building code. Resume state never enters the aggregate JSON. The retry halves the microbatch and reruns the same effective batch, not a smaller training sample. If optimizer execution itself OOMs or parity fails, the job stops rather than promoting an unverified checkpoint.

The model uses separate donor and recipient towers plus a past-only time-decayed GRU and masked attention over admissible thoracic and waitlist events. Untimed device, additional HLA and discharge records are linked for audit rather than fed into a causal clock. Organ risk and lab heads are not a pretrained foundation model, and the alignment penalty does not prove representation independence. CPU comparators are fitted once per fold. The release distinguishes the five per-seed results, their metric means, and scores from averaged individual risks or recalibrated ensemble lab quantiles. No automatic upload, shared job launch, or clinical deployment is part of this command. Review any aggregate for study-policy disclosure constraints before moving it out of approved storage.

## Workstation verification

From the project root on Windows, use these commands in PowerShell. Run large jobs serially. A `.venv` package install is neither needed nor authorized.

```powershell
$py = 'C:\Users\kamle\research-project\.venv\Scripts\python.exe'
$torch = 'C:\Users\kamle\Videos\New folder (2)\python.exe'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
& $py -I -B -m pytest -q -p no:cacheprovider 05_Implementation/tests 05_Implementation/test_v4_breakthroughs.py 05_Implementation/test_v5_frontier.py 05_Implementation/test_v6_pan_optn.py
$env:V6_REQUIRE_TORCH = '1'
& $torch -I -B -m pytest -q -p no:cacheprovider 05_Implementation/test_v6_pan_optn.py
& $torch -I -B 06_Experiments/Unified/v6_a100/run_v6_a100.py --mode smoke --device cpu --require-torch
```

Run the public CPU suite with the canonical UCI member (the supplied outer UCI ZIP wraps a nested RAR). The public Zenodo loader uses bounded exact member ranges; it does not request the MAG bundle.

```powershell
& $py -I -B 06_Experiments/Unified/v6_a100/run_v6_a100.py --mode pilot --public-only --uci-archive 'C:\Users\kamle\research-project\data\ckd_extract\Chronic_Kidney_Disease\chronic_kidney_disease_full.arff'
```

Set `PAN_OPTN_WORK` to your approved private workspace before running this block. The new cache uses a versioned subdirectory so it does not overwrite v6's earlier layout. `pilot` builds the cache if absent; use `--mode build_cache` instead to stop after materialization. `--mode audit` performs a streaming aggregate-only recount. The registry pilot requires this approved manual run; it was not executed against private records here.

```powershell
$root = 'C:\Users\kamle\OneDrive\Desktop\BTP PROJECT'
$py = 'C:\Users\kamle\research-project\.venv\Scripts\python.exe'
if (-not $env:PAN_OPTN_WORK) { throw 'Set PAN_OPTN_WORK to an approved, non-OneDrive private folder.' }
$work = Join-Path $env:PAN_OPTN_WORK 'v6-audit-upgrade'
$parts = @(1..4 | ForEach-Object { Join-Path $HOME ('Downloads\OPTN_STAR_CSV-20261201T051606Z-1-00{0}.zip' -f $_) })
$audit = Join-Path $HOME 'Downloads\Transplant_Research_Audit_Complete_Package.zip'
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
& $py -I -B (Join-Path $root '06_Experiments\Unified\v6_a100\run_v6_a100.py') `
  --mode pilot --device cpu --no-public --star-archives @parts --audit-zip $audit `
  --work-dir $work --results (Join-Path $work 'results_cpu_registry_v6.json')
```

## Publication receipt

Run `python -I -B 06_Experiments/Unified/v6_a100/v6_publish.py` from the project root to render aggregate-only tables and figures. After the private pilot, add `--registry-cpu <reviewed-registry-aggregate>`; after the accelerator run, add `--a100 <reviewed-A100-aggregate>`. A pending file never contributes GPU numbers. The standalone `V6_REGISTRY_METRICS.tex` supplement separates stages and preserves each interpretation's denominator. The report is not evidence of causal contrast, external validation, or superiority.

The LaTeX sources have no shell-escape requirements. On a workstation with TeX Live or MiKTeX/`latexmk`, compile from `08_Documentation` with `latexmk -pdf -interaction=nonstopmode -halt-on-error Manuscript_v6_PanOPTN.tex`. This Windows installation and its checked WSL distributions did not provide a TeX engine.
