# V5 A100 runbook

**Research use only. [KIDPAN NOT SUPPLIED].** The full GPU experiment and CUDA parity must be run on the A100 before any GPU result is claimed. This runner does not discover accounts, upload data, or install software. STAR stays in its authorized location, mounted read-only, and is checked against the previously audited part002 SHA-256. The published project contains no patient-level rows or learned weights.

## 1. Prepare a separate environment

Use the project root and a Linux A100 worker with an NVIDIA driver compatible with the [official PyTorch 2.8.0 CUDA 12.8 wheel](https://pytorch.org/get-started/previous-versions/). Confirm `nvidia-smi` sees the device. The full STAR ingestion needs host memory as well as VRAM; reserve at least 24 GiB host RAM for that run. Do not point `V5_PRIVATE_CHECKPOINTS` to the project, OneDrive, or another shared location. Use institutional authorization/approved storage for both the source and any model checkpoints.

```bash
V5=06_Experiments/Unified/v5_a100
V5_ENV="$HOME/.venvs/renal-v5-a100"
python3.11 -m venv "$V5_ENV"
PY="$V5_ENV/bin/python"
"$PY" -m pip install -r "$V5/requirements_v5_a100.txt"
"$PY" -m pip check
```

Set `V5_STAR_ARCHIVE` to the authorized absolute path to the original STAR ZIP and `V5_PRIVATE_CHECKPOINTS` to a fresh private directory. On Linux, use owner-only `0700` permissions. Keep the same environment, source files, seed, CLI flags and directory when resuming. Changing the code or an admitted input invalidates the old folds; use a distinct private checkpoint directory for a new run. Resume only your own trusted checkpoints, never downloaded `.pt` files.

## 2. Train and render

From the project root, after setting both absolute paths:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
"$PY" -I -B "$V5/run_v5_a100.py" --mode train_a100 --seeds 5 --device cuda --bf16 \
  --star-archive "${V5_STAR_ARCHIVE:?Set the approved STAR path}" \
  --checkpoint-dir "${V5_PRIVATE_CHECKPOINTS:?Set the private directory}" && \
"$PY" -I -B "$V5/v5_publish.py" --cpu "$V5/results_cpu.json" --a100 "$V5/results_a100.json"
```

`train_a100` checks the v4 certificate and runs CPU and CUDA FP64 parity, a ragged causal forward/backward check, BF16 forward checks and an interrupted/resumed training fixture before fitting. It processes cohorts, outer folds and seeds serially on one device. FP32 parameters/losses are used with BF16 encoder operations. Checkpoints are atomic and bound to the source, code, fold indices, fit settings, seed and PyTorch build. A CUDA OOM during forward/backward reduces the microbatch, clears that attempt's gradients, restores RNG state and retries the same effective batch without dropping any rows. An unrecoverable error stops the job; completed epochs can be resumed. Disabling deterministic ops or changing data to get a passing run is not a valid result.

Use repeated `--cohort NAME` to diagnose a subset and `--output "$V5/run_subset.json"` to keep subset results distinct. A subset does not fill unexecuted slots. GSE142667 and GSE75693 fail closed for missing recipient grouping. A clean public-source download may also be unavailable: read every cohort status in the aggregate JSON. A successful driver exit alone is not evidence that all cohorts were measured.

The publication step reads only schema-validated aggregate JSON. It renders evidence tables and PNGs and regenerates the v5 Markdown and IEEE-style LaTeX source. It does not render model weights, private files or any prior manuscript edition. To compile the v5 source with IEEEtran installed, run LaTeX/BibTeX from `08_Documentation` (`pdflatex Manuscript_v5_Frontier.tex`, `bibtex Manuscript_v5_Frontier`, then two more LaTeX passes). Check the compiled figures, wide tables and publication venue requirements before submission.

## 3. Bounded workstation verification

Use the already-installed scientific interpreter documented in `05_Implementation/README.md`. Do not install dependencies into it. Run commands one at a time. From the project root in Git Bash:

```bash
V5=06_Experiments/Unified/v5_a100
PY='C:/Users/kamle/research-project/.venv/Scripts/python.exe'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
"$PY" -I -B -m pytest -q -p no:cacheprovider 05_Implementation
"$PY" -I -B "$V5/run_v5_a100.py" --mode smoke
"$PY" -I -B "$V5/run_v5_a100.py" --mode pilot --star-limit 4000
"$PY" -I -B "$V5/v5_publish.py" --cpu "$V5/results_cpu.json"
```

The CPU STAR availability scan uses a deterministic slice of at most 4,000 **people**, retaining complete eligible histories in that slice. A blocked admission or unsupported analysis is reported as such. The CPU pilot fits the scientific controls, not CUDA networks; an AST-only result must never be promoted to PyTorch runtime parity. To run actual Torch parity in an independently provisioned interpreter, use `--mode smoke --device cpu --require-torch`. To verify both the hardware and the mathematical layer before scheduling a long run, use `--mode smoke --device cuda --require-torch` on the A100. No raw JSON or patient-level artifact is needed for publication.
