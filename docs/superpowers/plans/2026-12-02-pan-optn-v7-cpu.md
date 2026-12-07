# Pan-OPTN v7 CPU Revision Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a component-isolated v7 CPU experiment whose data admission, candidate selection, calibration and publication can be audited separately, without claiming unmeasured gains.

**Architecture:** A common STAR loader builds the strict and recorded-clock views, then either writes a private admission-only receipt or hands those same views to the fitting path. Grouped development selects among fixed procedures; calibration and outer scoring consume the locked selection. Compile the public receipt serially and leave all real registry runs to the Windows operator.

**Tech Stack:** Python, NumPy, SciPy, scikit-learn, PyTorch CPU, pytest, and PowerShell. Reuse the installed environments and v4–v6 read-only adapters.

**Spec:** [`06_Experiments/Unified/V7_SOTA_SPEC.md`](../../../06_Experiments/Unified/V7_SOTA_SPEC.md), especially §§2–6 and 10, plus the approved additive spline, 95% UAE, TV retrieval, and shrunken-centroid extensions.

## Global Constraints

- Non-Git workspace; do not create commits or use worktrees. Each task ends with a runnable test and a verified increment.
- Never edit v1–v6, any of the 120 locked v4–v6 files, `.venv`, the raw ZIPs, `v6-audit-upgrade`, `A100_RUNBOOK_v7.md`, or either `Manuscript_v7_SOTA` file. No package installation. Check frozen bytes before and after.
- Use the existing `.venv` and Torch companion with `-I -B`, one thread per numerical pool, and no pytest cache. Run heavy processes serially. Keep input arrays memory-mapped where supported; use bounded blocks, and release large references and collect at candidate, cohort or phase boundaries. Stop with an honest partial receipt if host headroom is unsafe.
- No restricted rows, private counts, predictions, splits or checkpoints go to OneDrive, stdout, research tools, or a public receipt. Use only fresh subdirectories of `C:\Users\kamle\pan_optn_private_work\v7-sota` for the operator's audit and fits. Stream approved raw ZIPs read-only; do not extract or rebuild the frozen cache in place. Use original public/STAR codebooks and approved clock contracts, never guess a release-specific clock column.
- Never use built-in `WebSearch`. External lookups use public queries only; use Context7 for installed-library API checks. The existing CPU stack was observed as NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1, pandas 3.0.6, pytest 9.1.1 and Torch 2.12.0+cpu. Context7's nearest indexed Torch version was 2.14.1; verify API-sensitive behavior locally.
- No outer labels, calibration labels, or any other row of those components enter candidate selection. No claim of prospective validation on previously inspected folds. No private fitting or A100 run in this session. Unsupported clocks, overlap, endpoint support or computational cost produce named blocks, not substituted measurements.

## Review Focus

- Incomplete medication reporting versus explicit non-exposure: Task 1 exercises both and separates the visit clock from an invalid measured date.
- Empty auxiliary streams and same-day/wrong-lane clocks: Task 2 tests legacy preservation, strict quarantine and input immutability.
- Outcome-defining procurement table and all-missing columns: Task 3 tests the mask/value/combined matrices and unchanged frozen comparator bytes.
- Leaked held-out components through another family or another omission: Tasks 5 and 9 mutate an excluded component and test the training record and predictor.
- An OOM after some backward work, and a negative rank that creates an empty set: Tasks 6 and 7 test scheduler replay and coverage semantics separately.

## Verification shell

Use these commands from native Windows PowerShell. For a targeted test replace the test file argument with the listed `file::test` selector, retaining `-I -B -m pytest -q -p no:cacheprovider`. `V7_TORCH_PYTHON` is intentionally unset during the scientific run; the separate Torch suite is mandatory. Call `Assert-MemoryHeadroom` immediately before each test suite, smoke, full public benchmark, and each private leg. That starting check does not replace in-process bounded allocations or the workstation memory supervisor.

```powershell
$root = 'C:\Users\kamle\OneDrive\Desktop\BTP PROJECT'
$py = 'C:\Users\kamle\research-project\.venv\Scripts\python.exe'
$torch = 'C:\Users\kamle\Videos\New folder (2)\python.exe'
Set-Location -LiteralPath $root
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
$env:V7_REQUIRE_TORCH = $env:V6_REQUIRE_TORCH = '0'
Remove-Item Env:V7_TORCH_PYTHON -ErrorAction SilentlyContinue
$run = Join-Path $root '06_Experiments\Unified\v7_a100\run_v7.py'
$publish = Join-Path $root '06_Experiments\Unified\v7_a100\v7_publish.py'
$cases = '05_Implementation/test_v7_sota.py'
function Assert-Passed([string]$Step) {
    if ($LASTEXITCODE -ne 0) { throw "$Step failed (exit $LASTEXITCODE)" }
}
function Assert-MemoryHeadroom {
    $os = Get-CimInstance Win32_OperatingSystem -ErrorAction Stop
    if ($os.FreePhysicalMemory -lt (2 * 1024 * 1024)) {
        throw 'Less than 2 GiB physical memory available; do not start this leg'
    }
}
$checkFrozen = @'
import sys
from pathlib import Path
sys.path.insert(0, str(Path('05_Implementation').resolve()))
from v7_sota.release import verify_frozen
r = verify_frozen()
assert r['v4_files_verified'] == 68 and sum(r['v5_v6_files_verified'].values()) == 52
print('Frozen: 68 v4 + 52 v5/v6')
'@
& $py -I -B -c $checkFrozen
Assert-Passed 'pre-change frozen hash verification'
```

Keep the red output only if the failure is the targeted assertion or a specifically absent interface, not a fixture/import/configuration typo. Run the same targeted command again after implementing the task; then run its surrounding fixture selection. Do not call a synthetic API probe a completed real-data run.

---

## Stage 1 — Admission builders and private census

### Task 1: Recorded CNI, two baseline clocks and donor-control eligibility

**Files:** `05_Implementation/v7_sota/causal.py:40`, `05_Implementation/v7_sota/registry_inputs.py:78`, `06_Experiments/Unified/v7_a100/protocol.json`, `05_Implementation/test_v7_sota.py`.

**Interfaces:** `cni_masks(reported, tac, csa, mtor, bela) -> (exclusive, no_recorded_prior, explicit_zero_prior)`; `cni_lab_date(measured, day, ready, measured_missing, *, visit_proxy) -> ndarray`; `primary_cni_inputs(export, th, forms, groups, folds, registry, *, visit_proxy=False, admission_only=False) -> (arrays_or_none, private_counts)`. Both lanes set the existing `group`/`fold` using the absolute episode lock. Donor-clock audit is independent of which one control is chosen for analysis.

- [ ] Add the red test and run `& $py -I -B -m pytest -q -p no:cacheprovider "$($cases)::test_cni_recorded_masks_and_clock_order"`.

```python
def test_cni_recorded_masks_and_clock_order():
    from v7_sota.causal import cni_masks, cni_lab_date
    exclusive, absent, zeros = cni_masks(
        np.array([1, 1, 1, 1, 0, 1, 1], bool), np.array([1, -1, 1, 0, 1, -1, 0]),
        np.array([-1, 1, 1, 1, 0, -1, 0]), np.array([-1, -1, 0, 1, 0, 0, 0]),
        np.zeros(7, int))
    np.testing.assert_array_equal(exclusive, [1, 1, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(absent, [0, 0, 0, 0, 0, 1, 1])
    np.testing.assert_array_equal(zeros, [0, 0, 0, 0, 0, 0, 1])
    m, d, a = map(np.array, ([5, np.nan, 9, np.nan, np.nan], [6, 6, 6, 7, 6], [7, 7, 7, np.nan, 7]))
    missing = np.array([False, True, False, True, False])
    np.testing.assert_equal(cni_lab_date(m, d, a, missing, visit_proxy=False), [5, np.nan, np.nan, np.nan, np.nan])
    np.testing.assert_equal(cni_lab_date(m, d, a, missing, visit_proxy=True), [5, 6, np.nan, np.nan, np.nan])
```

- [ ] Implement these predicates; keep the loop's entire candidate count before labs/future follow-up, and record the original explicit-zero comparator count separately. Preserve `measured_missing` from the raw field in the v7 projection (verify the locked form/episode join, no frozen loader edits); an unparseable nonmissing date must not become a visit proxy.

```python
def cni_masks(reported, tac, csa, mtor, bela):
    return (reported & ((tac == 1) ^ (csa == 1)) & (mtor != 1) & (bela != 1),
            (tac != 1) & (csa != 1),
            reported & (tac == 0) & (csa == 0))


def cni_lab_date(measured, day, ready, measured_missing, *, visit_proxy):
    event = np.where(visit_proxy & measured_missing, day, measured)
    ok = np.isfinite(ready) & np.isfinite(event) & (day <= ready) & (event <= ready)
    return np.where(ok, event, np.nan)
```

- [ ] Feed the same effective lab dates to baseline selection and composite capture. Keep `ready[earlier] < t`, lab date in `[t - baseline_max_age_days, t)`, documented prevalence exclusion and the fixed lookback without requiring a future visit. Distinguish form, episode and component counts at every exclusion, disjoint reports and simultaneous ties, pure recorded overlap (arm support per fold/organ/era), and the later proper-fit propensity overlap. Count measured, visit-only, common and conflicting eligibility; only fit the visit-date lane when requested. Use the same `body` function for audit and fitting, skipping materialization of outcome/lab vectors in `admission_only` if they are not needed for any count. Do not display exact private counts.
- [ ] Add tests to the existing synthetic composite and archive fixtures: no post-index capture is not an exclusion; recorded vs explicit-zero incident gates on nonempty prior windows; conflicting known clocks cannot become visit dates; any earlier recorded active disqualifies incident status; CNI floor and class support drive an explicit blocked status. For donor timing, permit declarative mappings for `AGE_DON` and `BMI_DON_CALC` on `THORACIC_DATA` or `DECEASED_DONOR_DATA` only after `_clock_fields` and the absolute receiver/donor join checks. Audit header presence, nonmissing values, unique linkage and independently clock-admitted values separately across both lanes. Extend `_clock_fields` rejecting administrative/QA strings even when both fields exist; no mapping means unknown eligibility (not timing inferred from age). On the deceased source require audited donor-unique keys and reject conflicting source values instead of resolving by table order. No control is substituted after observing a result.
- [ ] Re-run the red test and `& $py -I -B -m pytest -q -p no:cacheprovider $cases -k 'cni or clock_admission'`. Do not run the raw STAR audit during this task.

### Task 2: Named history schemas without legacy overwrite

**Files:** `05_Implementation/v7_sota/clocks.py:11`, `05_Implementation/v7_sota/registry_inputs.py:423`, `05_Implementation/v7_sota/training.py:52`, protocol and v7 tests. Read frozen `v6_pan_optn/registry_inputs.py:26,71` only.

**Interfaces:** `merge_history(legacy, tokens, landmarks, rows, cap, *, lane) -> (ragged, counts)`. Token columns: aligned `episode`, `event_day`, `available_day`, `source_key`, `modality`, named `values` (with NaN for absent), and verified availability from the trusted contract, not a user-supplied record flag. `study['history_lanes']` has `strict` and `recorded` ragged views; `seq_*` from v6 remain byte-identical and are never used as strict. `JointInput` selects one compatible lane before proper-only scaling and packing.

- [ ] Write `test_v7_history_merge_preserves_legacy_and_keeps_strict_lane_empty` using a `(1,14)` payload `[SCR, BMI, EF, FEV, tac, csa, mtor, bela, CPRA, dialysis, ventilation, dobutamine, followup_tag, listing_tag]`, offsets `[0,1]` and `seq_days=[-5]`. Give `merge_history` an empty token mapping for both lane calls. Assert original bits unchanged, strict offsets `[0,0]`, recorded offsets `[0,1]`, and the nonmissing listing CPRA appears in the named `cpra` channel. Add fixtures of a licensed earlier token, a duplicate key, equal-origin clock and an all-missing row; only the earlier valid unique token enters the strict prefix. Mutate all quarantined payloads and assert identical prefix tensors.
- [ ] Run `& $py -I -B -m pytest -q -p no:cacheprovider "$($cases)::test_v7_history_merge_preserves_legacy_and_keeps_strict_lane_empty"`. Expect missing merger or overwritten legacy.
- [ ] Build each lane independently and return sibling objects, not a `.update(hist)` on the frozen dictionaries. Core invariant at `registry_inputs.py:439` becomes:

```python
legacy_history = {k: studies[name][k] for k in ('seq_offsets', 'seq_days', 'seq_values')}
lanes, counts = {}, {}
for lane in ('strict', 'recorded'):
    lanes[lane], counts[lane] = merge_history(legacy_history, admitted_tokens[lane],
                                             landmark, replay[name][3], opts['history_cap'], lane=lane)
studies[name]['history_lanes'] = lanes
history_audit[name] = counts
```

- [ ] Decode the two tags and channel widths explicitly, verify relative-time units, and preserve v6 tokens under `recorded` even if aux rules are empty. Read `THORACIC_WLHISTORY_DATA` in bounded projected chunks, require both listing uniqueness and event/report provenance, and parse clocks at supported precision. Strict consumes verified source event/availability records; a cached `seq_day` supplies only relative recorded readiness. Retain raw event/readiness only in memory; store named tag/mask, age and annotation lag for admitted tokens. Deduplicate on `(episode, modality, source_key)` when the source supplies identity; quarantine contradictory duplicates. For cached rows without raw event keys do not claim identity with a re-read raw token: a modality comes from extended source replay **or** the cache, never both without a verified join. Use the existing finite/order gate and deterministic commutative same-time merging; cap per episode after admission. Record separately source rows, token uses at both landmarks, rows/components with history, and the reasons for every exclusion. Count retained/capped regardless of downstream endpoint labels.
- [ ] In packing, use the lane's computed width; test proper-only transforms, time-axis and padded masks for all-missing sequences; validate strict prefix slopes in Task 6. Re-run the red test and `& $py -I -B -m pytest -q -p no:cacheprovider $cases -k 'history or clock'`.

### Task 3: Registry parity and documentation-ablation views

**Files:** `05_Implementation/v7_sota/registry_inputs.py:293,402`, `05_Implementation/v7_sota/registry.py:67,71,377`, `05_Implementation/v7_sota/causal.py:258`, `05_Implementation/v7_sota/training.py:22`, v7 tests and protocol.

**Interfaces:** `admitted_blocks(study, view) -> dict[str, ndarray]` for `values`, `masks`, `combined`. The raw block arrays have fixed columns after source/clock quarantine. `matched_design(blocks, scales, view) -> ndarray` concatenates them for Ridge/Boost or supplies the same matrices by block for OrganNet. `study['x']` remains the frozen comparator input, not the strict design.

- [ ] Extend the recovery test with a synthesised `non_hrt_don` column and source-arm flags: changing either sentinel must not alter any strict design or recovery propensity design, or introduce a varying mask; changing donor age can. Verify `study['x'].tobytes()` stays unchanged; `values` has no mask columns; `masks` has no raw values; `combined` reconciles to each. Include all-missing and single-support columns. Run `& $py -I -B -m pytest -q -p no:cacheprovider "$($cases)::test_recovery_source_sentinel_removed_from_all_strict_views"` before the fix.
- [ ] Remove the assignment at `registry_inputs.py:421`. Do not pass `donor_status`, missingness from an excluded source-specific field, IDs or table membership as predictors. Compute only private aggregate missingness by source (`absent = (np.isfinite(v) == 0).sum(axis=0)` on projected/admissible named columns) without using outer outcomes to choose fields. For the matched strict tests, remove prohibited axes before making masks. One proper-fit transformation supplies all three views:

```python
miss = ~np.isfinite(raw)
values = (np.where(miss, proper_center, raw) - proper_center) / proper_scale
views = {'values': values, 'masks': miss.astype(values.dtype),
         'combined': np.column_stack((values, miss))}
```

- [ ] Route matched Ridge, Boost and OrganNet through the admitted block/mask ledger with identical rows and feature eligibility. Where comparison deliberately gives Boost raw admitted values with NaNs, log that handling as a different estimator within the same data contract; the values-only ablation must be pre-imputed for all. Fit centers, scales and variance floors on proper data only. Retain frozen comparator separately; use the same groups, outcomes and common clock/eligibility rows for comparisons. Across registry studies, report paired masks/values/combined contrasts by target, including CNI outcome/propensity common support and the EF/FEV transfer where support permits, without labeling imputation artifacts as biology. Re-run target and `-k 'recovery or parity'`.

### Task 4: Shared pre-fit CLI and strict privacy boundaries

**Files:** `06_Experiments/Unified/v7_a100/run_v7.py:54,103,121`, `05_Implementation/v7_sota/registry_inputs.py:309`, `05_Implementation/v7_sota/release.py:83,101`, v7 tests.

**Interfaces:** `open_registry(..., full, *, admission_only=False) -> (arrays_or_none, diagnostics, identity)`; `diagnostics['prefit'] = {'status': 'completed', 'cni': ..., 'history': ..., 'recovery_missingness': ..., 'donor_controls': ...}` has only admitted enumerations and scalar summaries. Private audit writes `v7_clock_audit.json`, with no measured cohort entries and no model completion assertion. A completed audit can document blocked inputs.

- [ ] Build synthetic four-part/authorized-cache fixtures (extend the existing synthetic archive tests) and add `test_v7_audit_is_prefit_private_and_complete`. Invoke `main` with `--mode audit --no-public`; instrument an import sentinel for `v7_sota.training` and `v7_sota.registry`, and assert audit completed without either, no checkpoint, no source IDs/raw forms in the JSON, required census sections, and rejection of a synced `--work-dir` or a public receipt containing audit. Run the targeted test red. A real ZIP is never a test fixture.
- [ ] Set private-only paths before input access; require the explicit read-only locked cache for the operator audit and validate its definition and absolute fold identity. Deny a previously used work path for a fresh audit receipt/checkpoint; retain a same-provenance epoch-only resume rule for pilots. Common path:

```python
admission_only = a.mode == 'audit'
arrays, diagnostics, source = open_registry(a.star_archives, a.audit_zip, base, a.v6_cache,
                                           legacy, cfg, gpu, admission_only=admission_only)
result['audit'] = diagnostics
if admission_only:
    assert arrays is None and diagnostics['prefit']['status'] == 'completed'
    atomic_json(path, validate_receipt(result))
    return 0
```

- [ ] Call the same CNI/history/recovery builders as the pilot, and collect the recorded audit contrast on the same source pass. Project only required columns, do not hold four expanded ZIPs or all source streams in RAM concurrently, and drop `donors`, intermediate lookup tables and token chunks after consuming them. Preserve existing manifest and per-array hash verification. Serialize only typed aggregate ledgers, no dynamic member keys or timestamps that could identify a person. In logs report only task statuses, not counts. Verify the aggregate loader rejects private data as public input. Run `-k 'audit or publisher or cni or history or parity'` before writing Stage 2 code.

---

## Stage 2 — Prespecified candidate selection

### Task 5: Inner tournament and frozen budgets

**Files:** `05_Implementation/v7_sota/registry.py:71,377`, `05_Implementation/v7_sota/training.py:157`, `05_Implementation/v7_sota/composition.py:195`, `05_Implementation/v7_sota/diagnosis.py:112`, `06_Experiments/Unified/v7_a100/protocol.json`, `05_Implementation/test_v7_sota.py`. No cross-pillar framework is needed; each existing driver owns its tournament.

**Interfaces:** Registry reuses `_fit_variation` with explicit inner proper/validation component sets (and inner calibration where needed). Return `candidate_support`, `scores`, `logical_steps`, `selected_id`, and `reason` as aggregate fields. Public drivers produce analogous diagnostics without private inputs. All nodes fit exclusively on provided slices.

- [ ] Add `test_tournament_does_not_fit_an_outer_or_calibration_component` with the same linked component in different families, sentinel held-out feature/labels, and permutation check; assert forbidden overlap raises before any fit and legal selections do not change when out-of-scope data change. Guard entry:

```python
forbidden = set(calibration_groups) | set(outer_groups)
for tr, va in inner_component_folds:
    if (set(tr) & set(va)) or (set(tr) | set(va)) & forbidden:
        raise ValueError('inner split overlaps reserved components')
```

- [ ] At each outer fold, freeze candidate IDs and all grid values in `protocol.json` before the first revised public run. Use a staged comparison, not the Cartesian product: compare each mechanism at common proper training and fixed draws before a locked joint finalist round. Record per-candidate outcome masks, successful steps, timing and resources. Suggested prespecified CPU budgets: 600 logical joint steps for first/final family comparisons; 1,200 for a separate equal-budget finalist comparison; intact units per batch 128 and microbatch 32; both transfer-adaptation/target-only 200 successful target updates; candidate-only finer checks use the same inner-fold subset and seed across arms. Do not count attempts or declare exposure equality based only on steps: log rows, family draws and pretraining work. Resource limits are safety/feasibility only, never recommend a candidate from a partial result. Choose the minimum proper loss, with paired one-SE simpler tie rule on held-out **components**. Apply supported Brier/pinball/width/TV thresholds in their declared targets and keep distinct Pareto tradeoffs rather than cherry-picking endpoints.
- [ ] Add inner-calibration partitions independent of both inner training and validation for selecting width; final proper refit cannot use its final calibration rows for any selection. Seal the selection/lock fingerprints before scoring the outer fold. Keep each fold's outcomes available for evaluation once, not for comparing hyperparameters across folds. Run the exact target and the nested isolation regression tests.

### Task 6: Wide start, additive splines, history, efficient ensemble and replay

**Files:** `05_Implementation/v7_sota/network.py:65,162,222,279,341`, `05_Implementation/v7_sota/training.py:22,85,157`, `05_Implementation/v7_sota/registry.py:228,248`, protocol and v7 tests.

**Interfaces:** `fit_wide_joint(studies, proper, inputs, opts) -> wide_state` (proper-only block coefficients and time intercepts); `OrganNet.initialize_wide(wide_state)`; `checkpoint(..., *, scheduler, steps)` and paired `load_checkpoint` return step count and microbatch state, with the same model/scheduler initialization order. Keep existing return keys consumed by inference and `pair_log_odds`; member axes are explicit at the loss and CIF aggregation boundaries.

- [ ] Extend `_torch_pair_case` and `_torch_replay_case` with exact step-zero logits, zero-initialized spline coefficients with nonzero gradient, and `<=1e-12` mate cancellation under a large donor intercept, per member. On the strictly feature-additive donor branch check mixed coordinate differences vanish, separately from mate cancellation. Extend FP64 cases comparing analytic/backprop gradients with central differences away from interpolation knots, at `1e-8`. Inject an OOM after a partial backward pass and compare resumed steps, LR sequence, optimizer tensors and parameters across a warmup boundary. Run `& $torch -I -B -m pytest -q -p no:cacheprovider $cases -k 'torch_core and (pair or replay or fourier)'` with `V7_REQUIRE_TORCH=1` and observe target failures before edits.
- [ ] Fit per-family proper-input scalers and proper-wide competing logits. Fold exposure days and events into a convex penalized shared objective; the cause logit vector uses no-event reference zero. For exposure-count matrix `days` and one-hot cause-events `observed`, the per-row/bin normalizer and gradient are:

```python
recorded = days + observed.sum(axis=-1)
logz = np.logaddexp(0., scipy.special.logsumexp(eta, axis=-1))
nll = (recorded * logz).sum() - (observed * eta).sum()
residual = recorded[..., None] * np.exp(eta - logz[..., None]) - observed
```

  Accumulate design transpose products by block; no expanded daily records. Use supported Bernoulli wide anchors for DGF/recovery. Initialize the spline candidate as the proper fitted linear predictor plus zero-coefficient univariate PLE hinge channels (or compare a cubic spline alternative if continuity of slope is required). Piecewise-linear channels are continuous, not smooth at knots. Add nonlinear interaction residuals only as zero-gated corrections to finite nonzero subnet outputs. For the strict additive donor arm never mix donor channels before their sum; member-specific donor terms see exactly the common donor vector and task/cause. Test `wide_only`, `wide_ple`, `wide_fourier`, `wide_ple_linear`, and proper budget single versus rank-one TabM-style multi-member heads. Treat `r` and `c` as separate from `d` in every arm. Compute mate odds directly from non-donor logits, per member; the probability mixture need not cancel. Check CIF probability conservation and full-risk Shapley variance allocation using fixed proper references, including the noncancelling CIF fixture.
- [ ] Add proper-only, pre-origin physiological transforms in named compatibility/recipient columns: dimensionless eGFR/BMI, BSA and age ratios; cold-hours × DCD and positive-denominator age/SCr alternative; adult CKD-EPI 2021 with documented mg/dL; baseline VAD/dialysis/MELD; verified `HLAMIS × CPRA`. Unsupported operands remain masked; no acute-donor GFR or mechanism claim. Compare static versus strict summaries/GRU/decayed attention, with recorded-clock lane separate. Histories carry per-modality time slopes with at least two distinct supported observations, `log1p((t0-A)/365)`, and clock lag. Use vectorized attention over declared valid tokens, mask missing/all-masked queries explicitly, and assert an empty prefix returns exactly zero contribution. Never pool padding in a feature fit.
- [ ] Sample intact pair/singleton units within task at registered exponents `0`, `0.5`, `1` (task mass to that power). Log realized task counts. Compare fixed loss weights with bounded learned log variance weights on nonnegative losses; normalize each task on the full logical batch. Compare NLL, NLL + support-gated IPCW Brier, and NLL + Brier + a `softplus` comparable-case/control rank term for 365/1,825 days. `CensorKM` fits only proper training, competing known events are controls, early censored subjects are unknown. Compute Brier denominators and rank pairs over the full logical batch, not per-microbatch means. Use unbiased/support-matched ranking as an objective ablation, not as a claim of identified treatment effects.
- [ ] Keep scheduler stepping after `update` returns successful; a forward/backward OOM restores RNG and gradients and retries the identical logical batch. An optimizer-step OOM remains a hard stop from the last safe checkpoint. No microbatch-varying dropout or fresh sampling on retry. Maintain `time_bias`, model, optimizer, scheduler, RNG, successful steps, phase/epoch and position in the atomic provenance-locked checkpoint. Compare constant and linear-warmup/cosine schedules; reconstruct them before loading state. After:

```python
micro, retries = update(net, optimizer, batch, pairs, opts, micro, bf16, capacity)
completed_steps += 1
scheduler.step()
```

  commit state only after step success. Test against a direct run from the same restart, intact units and full-batch dependence penalty, not per-slice HSIC/dCor. Run the Torch subset and record exact failures if any. Leave the A100 runbook and manuscripts unchanged.

### Task 7: Asymmetric log-SCr CQR, 365/1,825-day survival and 95% UAE

**Files:** `05_Implementation/v7_sota/network.py:222`, `05_Implementation/v7_sota/sets.py:164`, `05_Implementation/v7_sota/registry.py:23,63,189`, `05_Implementation/v7_sota/survival.py:77,186`, `v7_a100/protocol.json`, v7 tests.

**Interfaces:** `cqr` accepts symmetric `(n,)` and asymmetric `(n,2)` left/right scales, preserves its `CQR` diagnostics; registry `lab_quantiles` has last axis `(0.05,0.50,0.95)` in log1p-mg/dL. Receipts retain matched row and component metrics by target and nominal rank. STAR survival rows are keyed by days `365` and `1825`; UAE retains the existing primary 60-month table and adds an `alpha_0.05` table at the same cap.

- [ ] Add a test to `test_signed_cqr_shrinks_within_support_and_retains_empty_sets` using two calibrated groups, `cal_q=[[1,3],[1,3]], y=[2,2], a=[[1,2],[1,2]]` and a test band `[1,1.2]` with `b=[1,2]` at `alpha=0.34`. Expected signed rank `-0.5`, inverted endpoints `[1.5,0.2]` before support clamp and `empty=True`. Show component maxima differ from duplicated row ranks. Exercise insufficient-rank infinity and no crossing for extreme logits. Add `test_uae_passes_requested_alpha_to_both_distinct_lanes` and a synthetic endpoint where model-driven personalized band endpoints differ and a high true cap atom is permitted. Run `-k 'cqr or restricted_survival or uae'` red.
- [ ] Decode via ordered positive widths, with proper medians/half-widths for initialization; e.g. `mid=softplus(raw_mid); low=mid*sigmoid(raw_fraction); high=mid+softplus(raw_upper)`. Use finite inverse transforms of properly floored initial widths. Only observed labs contribute and pair contrasts use declared paired medians rather than the old Gaussian variance. Use the pinball loss:

```python
err = target[..., None] - quantiles
pinball = torch.maximum(levels * err, (levels - 1) * err)
```

  Aggregate quantiles with common member weights and calibrate that deployed monotone output. Keep old Gaussian, frozen v6 CQR and recertified v6 component maxima benchmark lanes distinct. Change `sets.cqr` score to `maximum((l-y)/aL, (y-u)/aU)` (positive part only for excess) and endpoints to `[l-aL*q, u+aU*q]`; apply support intersection and `expm1` after empty check. Fit scales and choose signed/excess only on grouped inner development. Report component-macro widths, row and simultaneous coverages, empty count and paired uncertainty, not raw sharpness without coverage/support.
- [ ] Reuse one proper-outcome and censor fit for same-horizon survival candidates; loop over the declared horizons and pass `alpha` into both disjoint calibrators. Candidate families: centered median, predictive quantile endpoints, asymmetric tail, and lower-only. Index intervals as half-open with `tau+1` including the cap. Report cap-only sets, event/censor support and true interval endpoint dispersion. Use coarsened set component maxima for cautious simultaneous inference independently of modeled marginal DR estimates. `S(1825)<0.90` and `S(60)<0.95` are diagnostics, not commands to hide cap mass or retune origins; censoring can still yield full support. Preserve the v6 UAE 60-month, 90% comparison and label the 95% row secondary. Run both scientific and Torch targeted tests green.

### Task 8: Two cross-organ transfer experiments

**Files:** `05_Implementation/v7_sota/registry.py:343,377`, `05_Implementation/v7_sota/training.py:157`, protocol and v7 tests.

**Interfaces:** Via `_evaluate_transfer` retain `ef_only_source`, `ef_with_target_calibration`, and `ef_fev_adapted` on the same FEV-only **recipient SCr** test rows; add `renal_to_thoracic` on thoracic90/365 with `source_only`, `target_only`, `source_then_target`, and `joint` regimes. Each report carries its declared information regime, matched comparator, successful source and target step counts, and held-out lab/risk coverage.

- [ ] Add `test_transfer_forbids_target_component_in_source_fit` with one component appearing as both donor and recipient across families. Assert all reserved target groups removed from source proper, exact matched target rows/outcomes, and equal successful steps under a synthetic explicit three-step budget. Separately assert each registered adaptation and target-only budget is at least 200, and verify counting does not increment on OOM. Run `& $torch -I -B -m pytest -q -p no:cacheprovider "$($cases)::test_transfer_forbids_target_component_in_source_fit"` red.
- [ ] Separate source pretraining, target-proper adaptation and deployment target calibration; pass exactly one declared target-proper subset to both adaptation and target-only. Build source indices as `proper[name][~np.isin(study['group'][proper[name]], reserved_target)]`. Do not leak target proper labels into the source-only or target-calibration regimes, and never re-use source residuals as matched target calibration. EF/FEV are admission phenotypes, not the target label. Configure matched budgets and record pretraining cost; stress common denominator and zero support. Re-run target and lab/cqr checks.

### Task 9: TV retrieval, convex blending and equivariant LOCO

**Files:** `05_Implementation/v7_sota/composition.py:63,157,195,353,398`, `05_Implementation/v7_sota/sets.py:73`, protocol and v7 tests. Use read-only `v6_pan_optn/public.py:74` and `v6_pan_optn/geometry.py:16` as references.

**Interfaces:** New `_TransitionMedian` supplies point predictions to `_Training` using only proper-person transitions. `fit_loco_scale(retained, fixed_learner, opts)` returns an omission-local callable positive scale. Existing fixed unit-scale `_loco` reference remains in receipt; learned scales use `TVJackknifeStream` with identical exact rank rules.

- [ ] Add `test_tv_transition_median_matches_dense_kkt_and_group_exclusion` using `np.eye(3)` and weights `[0.4,0.35,0.25]`: unconstrained coordinate medians are all zero, while the exact constrained optimum is `[1,0,0]` with expected TV `0.60`. Check that result and a tied counterpart against a dense constrained LP and the KKT conditions. Add `test_loco_scale_does_not_depend_on_omitted_payload`: permute input rows and group labels, change every response/trajectory in omitted group (but keep the same query features), compare retained fit and scale on a fixed query, and compare dense vs streamed exact/envelope memberships and radii including small-n full-support. Run `& $py -I -B -m pytest -q -p no:cacheprovider $cases -k 'tv_transition_median or loco_scale or streaming_loco'` red.
- [ ] Restore the actual exact-median `ExactAtlasFit` grid across `CLOCKS[0..3]`, with no borrowing and the frozen supported borrow weights, plus spherical-power. Evaluate on identical grouped forward pairs along with persistence, proper prefix-only equilibria, CLR/replicator drift, and fast exact-TV power. Do not call a Hellinger approximation exact; prove equality on fixtures and only run candidates inside the safe bounded budget. Cache the bank and repeated sorted Atlas work once per proper subset, not per hyperparameter. Release it after the candidate phase.
- [ ] Retrieval uses origin-only distances (Aitchison with locked zero replacement, Hellinger or Bray–Curtis) plus log-lag distance, normalized by proper-fit scales. Compare proper-only bandwidth multipliers `{0.5,1,2}` and stable bounded neighbor sizes `{16,32,64}`; include tied boundary weights without relying on input/person order. For each prediction, solve the exact weighted finite-neighbor problem:

```python
lw = -origin_distance / bandwidth - np.abs(log_lag - query_log_lag) / lag_bandwidth
w = scipy.special.softmax(lw) * proper_person_pair_weight
w /= w.sum()
p = tv_anchor(neighbor_destinations, w)
```

  The exactness is for the empirical conditional retrieval distribution, not the unknown population forecast. Use a bounded `q × K` tile in retrieval and one median at a time or a verified binned per-subset acceleration. Fit lag-dependent convex weights over candidate forecasts from proper OOF pairs; for each prespecified lag bin minimize `sum(person_weight * auxiliary_abs_residual)/2`, with linear inequalities `u[j] >= ±(sum(theta[f]*prediction[f,j]) - truth[j])`, `theta>=0`, `sum(theta)=1`. Learn on short-lag and full support within the same folds; compare all-ordered TV plus the day 5→6 subtask where observed. Do not select on either outer error. Store timing and actual coverage only when an outer test is later executed.
- [ ] Inside each omitted-person fit, regress `log(max(error_floor, TV_error))` on retained-person OOF features: lag, entropy, richness, Herfindahl, predicted drift. Use weighted ridge with weights summing equally by person and a positive floor/clip. Exact nested leave-two forecasts, if cached, are indexed by the identical unordered training-subset omission, not a pooled model that saw the omitted person. Use chunks/sufficient statistics, not an omitted-model × pair × taxon array. E.g. `b = np.linalg.solve(Z.T @ (w[:,None]*Z) + penalty, Z.T @ (w*log_tv))`, `scale = np.clip(np.exp(Zq@b), lower, upper)` with separate unpenalized intercept and defined degenerate handling. Evaluate the omitted score and new envelope with the *same* omission's predictor and scale. Preserve the unchanged fixed-power learner and unit scale. Prove relative scales, not a uniform multiplier, change the rank geometry. Benchmark fit+score and accounted additional memory separately from RSS and loading, under `<30 s`/`<25 MB` goals, and report any misses rather than using test labels for optimization. Verify all TV rank/streaming/closure tests.

### Task 10: Leakage-free diagnostic base/meta tournament

**Files:** `05_Implementation/v7_sota/diagnosis.py:44,74,112,142`, protocol and v7 tests.

**Interfaces:** `_bases(...)` returns named admitted base columns, preserving `c5_logistic` exactly. `fold_probabilities` returns final scores, weights keyed by unique base name, and aggregate nested metadata. Keep equal total weight per person for model selection; keep the exact v6/C5 comparator and split.

- [ ] Add `test_diagnosis_meta_nested_duplicate_and_outer_sentinel`; copy one OOF column three times, perturb all held-out labels then group features forbidden from a recorded fit, and assert equivalent unique base weight, unchanged fit under held-out label mutation, and exactly one validation prediction per group/row. Add `test_native_shrink_gram_matches_dense_ledoit_wolf_and_centroid_threshold` with a small proper-centered array, plus constant/mixed-person label support. Run `-k 'diagnos or shrink_gram or centroid_threshold'` red and update existing test-array expectations only where the new base IDs deliberately change.
- [ ] Fit transforms to each base training partition only. Keep count CLR on justified nonnegative compositions; no duplicated native CLR base. Add score vectors for thin native covariance shrinkage, RBF/cosine kernels and proper-only midrank/probit. Use a training person-level centered matrix (not rows as independent degrees of freedom). `G=Z @ Z.T`, `s2=np.square(G).sum()/n**2`, `mu=np.trace(G)/(n*p)`, `delta=s2-p*mu**2`, and `beta=(np.square(np.diag(G)).sum()-n*s2)/n**2` give the covariance shrinkage weight `clip(beta/delta,0,1)` on supported rank. Check against scikit-learn's dense coefficient and apply the covariance inverse via thin SVD, flooring outside stable positive support. Never allocate a features-squared matrix. Fit weighted precomputed kernel ridge on the training Gram only; query Gram has one column per proper sample and a fixed probability map tested before meta calibration. Derive RBF width on proper pairs, use cosine with defined zero vector, and tune predeclared ridge strengths. For midrank use `(n_less + n_equal/2 + 0.5)/(n+1)` and a proper empirical column CDF; monotonic rank scaling does not remove batch effects.
- [ ] Add diagonal nearest shrunken centroids by Tibshirani et al. (PNAS 2002 `10.1073/pnas.082099299`, original methods located in PMC124443), selecting a soft threshold in `{0.5,1,2}` with held-out people. With one suitable training summary per person, use pooled within-group SD with a positive median stabilizer, `m_k = sqrt(1/n_k - 1/n)`, `d=(centroid_k-centroid_all)/(m_k*(s+s0))`, `d_new=sign(d)*maximum(abs(d)-threshold,0)`. Use corresponding shrunken prototypes and prior-adjusted squared-distance logits. Use Smyth moderated variance `(df*s2 + df0*s02)/(df+df0)` with parameters fitted only from proper residual log variances and person-level df, then compare stability ElasticNet. Where mixed labels within people make a naive independent person df invalid, log base-specific unsupported status or an explicitly weighted person-block calculation, not artificially inflated degrees of freedom. Keep other supported bases in competition.
- [ ] For each meta-validation fold generate a **new** OOF matrix within its own training groups. Collapse columns deterministic by earliest base ID when identical to declared tolerance there (retain C5 when applicable); no ev predictions or labels decide duplicates. Compare L2 grid `{0.0002,0.002,0.02}`, weak-base pruning and identity/temperature/shrunk-slope monotone calibrators trained on grouped OOF. Choose by paired component proper loss with a documented Brier check, then refit procedure on outer development, preserving explicit insufficient-class C5 lane. Report AUROC/Brier/component log-loss and paired intervals separately on all three measured GEO cohorts. The target is to improve all three; report mixed or contrary results rather than choosing by outer scores.
- [ ] Confirm kernels and centroid APIs on installed scikit-learn 1.9.1 if using them. Context7 confirmed the nearest-centroid shrink interface and the general precomputed Gram convention; local tests must validate actual probability semantics and equality to direct computation. Re-run stack finite differences (existing analytic score), nested tests, and the native/count examples.

---

## Stage 3 — CPU evidence, publication and operator handoff

### Task 11: End-to-end checks, public run and private operator instructions

**Files:** `05_Implementation/test_v7_sota.py`, `06_Experiments/Unified/V7_SOTA_SPEC.md`, `06_Experiments/Unified/v7_a100/v7_publish.py:69,167,200`. Do not add or edit A100 or manuscript files.

**Interfaces:** `V7_METRICS.md`/`.tex` from the current validated public receipt only; private publication `V7_REGISTRY_METRICS.md`/`.tex` under the specified private run. Public publication preserves the A100 pending status. The pilot sets `completed` only if every registered study is measured; strict unsupported contrasts retain a block reason. Receipt checks distinguish measurement completeness from performance gates.

- [ ] Expand publisher tests with synthetic completed public plus partial registry receipts. Assert nine measured/three quarantined public statuses, per-target matched comparators where defined, a 95% UAE table beside 90%, exact-vs-envelope lane distinctions, ROC/Brier/log-loss fields, no restricted scope leaks, and no writes to manuscripts. Add a guard in `validate_receipt` to reject `completed` registry receipts whose registered set is incomplete. Validate current code/protocol fingerprints before generating new public figures. Verify private output path is a child of the private receipt directory. Preserve numeric JSON and support checks as source of truth. Only change the publisher tables needed to represent the new receipt.
- [ ] Run full scientific pytest, separate Torch v7 pytest, smoke, and the frozen verification serially. Read exit codes and count tests/skips/warnings; do not re-use the old suite outputs.

```powershell
& $py -I -B -m pytest -q -p no:cacheprovider 05_Implementation/tests 05_Implementation/test_v4_breakthroughs.py 05_Implementation/test_v5_frontier.py 05_Implementation/test_v6_pan_optn.py $cases
Assert-Passed 'scientific pytest'
$env:V7_REQUIRE_TORCH = '1'
& $torch -I -B -m pytest -q -p no:cacheprovider $cases
Assert-Passed 'Torch pytest'
& $torch -I -B $run --mode smoke
Assert-Passed 'CPU smoke'
& $py -I -B -c $checkFrozen
Assert-Passed 'post-suite frozen hash verification'
```

- [ ] Use fresh results storage and one public run without `--cohort` or `--resume-results`. Do not overwrite a verified public report from a partial run. Keep source loading/fit/scoring serial. Rehash before promoting the new result. Render a staged report and compare deterministic Markdown tables to the validated receipt, then publish to the registered public location when complete. Preserve misses on all named metrics. `UCI_CKD` is an unchanged control, so report no nonexistent v7 score for it.

```powershell
$uci = 'C:\Users\kamle\research-project\data\ckd_extract\Chronic_Kidney_Disease\chronic_kidney_disease_full.arff'
$publicStage = Join-Path $env:TEMP ('pan-optn-v7-public-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $publicStage -ErrorAction Stop | Out-Null
$publicResult = Join-Path $publicStage 'results_cpu_v7.json'
& $py -I -B $run --mode pilot --public-only --uci-archive $uci --results $publicResult
Assert-Passed 'complete public CPU benchmark'
& $py -I -B -c $checkFrozen
Assert-Passed 'post-public frozen hash verification'
& $py -I -B $publish --public $publicResult --out-dir $publicStage
Assert-Passed 'staged public publication'
```

  Verify the JSON against fingerprints, measured ordered pairs, comparison directions and tables before replacing the registered result and report; explicitly retain the earlier evidence if the new benchmark is partial. Cite receipt fields and match confidence intervals to actual cohort/target/coverage units. No native BF16 claim.
- [ ] Verify actual registry CLI flags/scope against the synthetic fixture for audit, strict and separate sensitivity. Supply these commands only after the revised execution path passes tests. They are **operator-only** for the approved STAR source data. Check `$LASTEXITCODE` and status after every leg; do not run two heavy processes concurrently.

```powershell
$env:PAN_OPTN_WORK = 'C:\Users\kamle\pan_optn_private_work'
$privateBase = Join-Path $env:PAN_OPTN_WORK 'v7-sota'
$cache = Join-Path $env:PAN_OPTN_WORK 'v6-audit-upgrade\star'
$stamp = 'cpu-' + [guid]::NewGuid().ToString('N')
$auditWork = Join-Path $privateBase "$stamp-audit"
$strictWork = Join-Path $privateBase "$stamp-strict"
$proxyWork = Join-Path $privateBase "$stamp-clock-sensitivity"
$parts = @(1..4 | ForEach-Object { Join-Path $HOME ('Downloads\OPTN_STAR_CSV-20261201T051606Z-1-00{0}.zip' -f $_) })
$auditZip = Join-Path $HOME 'Downloads\Transplant_Research_Audit_Complete_Package.zip'
foreach ($p in ($parts + @($auditZip, (Join-Path $cache 'manifest.json')))) {
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { throw "Missing local input: $p" }
}
& $py -I -B $run --mode audit --device cpu --no-public --v6-cache $cache `
    --star-archives @parts --audit-zip $auditZip --work-dir $auditWork
Assert-Passed 'private admission audit'
$auditEvidence = Get-Content -LiteralPath (Join-Path $auditWork 'v7_clock_audit.json') -Raw | ConvertFrom-Json
if ($auditEvidence.scope -ne 'registry-private' -or $auditEvidence.audit.prefit.status -ne 'completed') {
    throw 'No completed admission-only receipt; do not fit'
}
& $torch -I -B $run --mode pilot --device cpu --no-public --v6-cache $cache `
    --star-archives @parts --audit-zip $auditZip --work-dir $strictWork
Assert-Passed 'strict CPU pilot process'
& $torch -I -B $run --mode pilot --device cpu --no-public --v6-cache $cache `
    --star-archives @parts --audit-zip $auditZip --work-dir $proxyWork --clock-sensitivity
Assert-Passed 'recorded-clock sensitivity pilot process'
$strictReceipt = Join-Path $strictWork 'results_cpu_registry_v7.json'
$proxyReceipt = Join-Path $proxyWork 'results_cpu_registry_v7.json'
foreach ($receipt in @($strictReceipt, $proxyReceipt)) {
    & $py -I -B $publish --registry-cpu $receipt
    Assert-Passed 'private publication'
}
```

- [ ] Check receipt completion **and** quantitative gates before updating an A100 artifact. For a one-shot private status/aggregate check, project fixed, tested keys only; keep the projection in `$strictWork`, not on stdout or in a synced path. Extend its whitelist to the newly tested risk/lab/history JSON schema before the final handoff.

```powershell
$registered = @('kidney','living','thoracic90','thoracic365','liver','recovery','thoracic_cni','thoracic_transfer')
$r = Get-Content -LiteralPath $strictReceipt -Raw | ConvertFrom-Json
if ($r.scope -ne 'registry-private' -or $r.stage -ne 'cpu') { throw 'Not a private CPU receipt' }
$rows = foreach ($name in $registered) {
    $study = $r.cohorts.PSObject.Properties[$name].Value
    $risk = foreach ($days in @('365','1825')) {
        if ($null -ne $study.risk) {
            $metric = $study.risk.PSObject.Properties[$days].Value
            if ($null -ne $metric) {
                [ordered]@{ days = [int]$days; rid = $metric.ridge.auc; bst = $metric.boost.auc; net = $metric.ensemble.auc }
            }
        }
    }
    [ordered]@{ study = $name; status = $study.status; risk = @($risk) }
}
[ordered]@{ stage = 'cpu'; status = $r.status; code_sha256 = $r.configuration.code_sha256; studies = @($rows) } |
    ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $strictWork 'private-cpu-summary.json') -Encoding utf8
if ($r.status -ne 'completed' -or (@($rows | Where-Object { $_.status -ne 'measured' }).Count -gt 0)) {
    Write-Warning 'CPU evidence incomplete; do not advance to A100'
}
```

- [ ] Private gate review: verify strict CPU matched Ridge/Boost and applicable frozen v6 improvements, same-lane positive history effects, CNI `measured` under legitimate support, and sharper log-SCr/transfer sets on matched simultaneous/row coverage. Maintain separately the coarsened certificate and marginal DR report. Until the operator returns qualifying receipts, do not update runbook or manuscripts; partial or weak evidence is an actual scientific result, not permission to manufacture a completed status.

## Execution ledger

Ruling: Use the approved non-Git workspace and this ledger rather than Git-only task scripts — the workspace has no `.git` and the plan prohibits creating one — replay evidence is tests and content hashes, not commits.

Pre-flight: Tasks 1–3 supply CNI, history and parity views to Task 4; Tasks 5–8 consume those same isolated inputs. Tasks 9–10 have their own public component units. Task 11 consumes the resolved receipt schema and not provisional model outputs. No cross-task interface requires a frozen-file change.

Ruling: Use a zero-coefficient additive PLE projection, an independently trainable zero ReZero gate with no decay, and a 128-row CPU microbatch where it fits — current user refinement — exact retry tests remain mandatory.

Task 1: CNI predicate, measured-versus-visit baseline, exclusive incident and donor timing checks RED→GREEN; targeted suite 4 passed. No private source access.

Tasks 2–4: Verified strict/recorded history packing and cache immutability, recovery source-sentinel exclusion and separated feature inputs, and admission-only private CLI routing RED→GREEN. Stage 1 combined suite: 16 passed. The CLI check substitutes the loader; the CNI fixture uses synthetic ZIPs. No real STAR audit or fit was executed.

Task 5: Global component-overlap guard RED→GREEN, 1 passed. The graph guard spans all families. Joint trials use two development rotations, a fixed 96-step preliminary budget and a 600-step final pilot budget; the complete-run test and any actual STAR selection remain unverified.

Task 6: Zero-projection additive PLE RED→GREEN; targeted PLE/paired odds/Fourier/replay checks 4 passed. Wide initialization, new optimizer schedules, candidate losses and per-member inference are implemented but still require the full Torch integration and smoke gates.

Tasks 7–8: Asymmetric CQR inversion and transfer-exclusion tests RED→GREEN. The synthetic joint registry/matching and transfer guard run passed (2 tests). No private clock lane, model, or transfer run was executed.

Task 9: Vectorized weighted TV and omitted-person scale RED→GREEN; all 6 targeted checks passed (including LP agreement and frozen reference tests). The proper nested prefix/lag convex blend was added before any real public evaluation.

Task 10: Training-only no-skill/duplicate pruning and Gram shrinkage RED→GREEN (4 targeted diagnostic tests passed). The public predictor now runs a nested group meta-evaluation with registered L2, pruning and calibration alternatives.

Task 11: The 95% UAE/quantile publication fixture failed on the old publisher and passed after its revision. Full scientific pytest: 269 passed, 15 skipped, 3 SHAP warnings. Torch v7 pytest: 70 passed. CPU smoke: exact checkpoint replay, retry error 0, FP64 blockwise error 2.04e-12 and periodic gate error 1.37e-10. All 120 frozen entries verified before and after. The public CPU benchmark was not started: two available-memory observations (1,430 and 1,648 MiB) were below the 2 GiB starting gate. The existing public receipt and reports remain from the prior executable. No private STAR run, A100 or manuscript changes.

Ruling: Keep the real-data verification gates open rather than lower the headroom limit — the host was below the approved minimum — no current public cohort performance, fit+score time, clinical lift, or strict CNI denominator can be inferred.

## Operator commands for the verified executable

Run in native Windows PowerShell when at least 2 GiB physical memory is available. Run the public leg first, serially. The private commands are operator-only; they use separate fresh folders and leave the ZIPs and v6 cache read-only. Without an independently documented clinical clock contract, the audit can complete with an unsupported strict clock or negative-control lane; do not replace that lane with the proxy.

```powershell
$root = 'C:\Users\kamle\OneDrive\Desktop\BTP PROJECT'
$py = 'C:\Users\kamle\research-project\.venv\Scripts\python.exe'
$torch = 'C:\Users\kamle\Videos\New folder (2)\python.exe'
$dir = Join-Path $root '06_Experiments\Unified\v7_a100'
$run = Join-Path $dir 'run_v7.py'
$publish = Join-Path $dir 'v7_publish.py'
$uci = 'C:\Users\kamle\research-project\data\ckd_extract\Chronic_Kidney_Disease\chronic_kidney_disease_full.arff'
$code = 'ff4080a1dfc5395397ba66300a0db4aea2ec6814ba34a72e3aaf927d26ccf7ab'
$protocol = '555528ca221d3a4505c5ed4eaf24eda39d936655fbc3989d86c80e2354ae6948'
$ErrorActionPreference = 'Stop'
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
function Assert-Headroom {
    if ((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory -lt 2097152) {
        throw 'Below 2 GiB physical memory; close other workload before starting'
    }
}
function Assert-NativeExit([string]$step) {
    if ($LASTEXITCODE -ne 0) { throw "$step failed (exit $LASTEXITCODE); keep staged evidence" }
}
function Read-V7Evidence([string]$path,[string]$scope) {
    $x = Get-Content -LiteralPath $path -Raw | ConvertFrom-Json
    if ($x.scope -ne $scope -or $x.stage -ne 'cpu' -or
        $x.configuration.code_sha256 -ne $code -or $x.configuration.protocol_sha256 -ne $protocol) {
        throw 'Wrong receipt scope, CPU stage, code or protocol fingerprint'
    }
    return $x
}

Assert-Headroom
$stamp = 'cpu-' + [guid]::NewGuid().ToString('N')
$stage = Join-Path $env:TEMP "pan-optn-v7-$stamp"
New-Item -ItemType Directory -Path $stage | Out-Null
$staged = Join-Path $stage 'results_cpu_v7.json'
& $py -I -B $run --mode pilot --public-only --uci-archive $uci --results $staged
Assert-NativeExit 'nine-cohort public benchmark'
$p = Read-V7Evidence $staged 'public'
$measured = @($p.cohorts.PSObject.Properties | Where-Object { $_.Value.status -eq 'measured' })
if ($p.status -ne 'completed' -or $measured.Count -ne 9) { throw 'Public receipt incomplete; do not promote' }
& $py -I -B $publish --public $staged --out-dir $stage
Assert-NativeExit 'staged public publication'
$files = @('results_cpu_v7.json','V7_METRICS.md','V7_METRICS.tex')
foreach ($name in $files) {
    if (-not (Test-Path -LiteralPath (Join-Path $stage $name) -PathType Leaf)) { throw "Missing staged $name" }
}
foreach ($name in $files) { Copy-Item -LiteralPath (Join-Path $stage $name) -Destination (Join-Path $dir $name) }
$public = Join-Path $dir 'results_cpu_v7.json'
```

```powershell
$env:PAN_OPTN_WORK = 'C:\Users\kamle\pan_optn_private_work'
$base = Join-Path $env:PAN_OPTN_WORK 'v7-sota'
$cache = Join-Path $env:PAN_OPTN_WORK 'v6-audit-upgrade\star'
$auditDir = Join-Path $base "$stamp-audit"
$strictDir = Join-Path $base "$stamp-strict"
$clockDir = Join-Path $base "$stamp-clock-sensitivity"
$parts = @(1..4 | ForEach-Object { Join-Path $HOME ('Downloads\OPTN_STAR_CSV-20261201T051606Z-1-00{0}.zip' -f $_) })
$aux = Join-Path $HOME 'Downloads\Transplant_Research_Audit_Complete_Package.zip'
foreach ($inputFile in ($parts + @($aux,(Join-Path $cache 'manifest.json')))) {
    if (-not (Test-Path -LiteralPath $inputFile -PathType Leaf)) { throw "Missing locked input: $inputFile" }
}
$star = @('--device','cpu','--no-public','--v6-cache',$cache,'--star-archives') + $parts + @('--audit-zip',$aux)

Assert-Headroom
& $py -I -B $run --mode audit @star --work-dir $auditDir
Assert-NativeExit 'private pre-fit STAR census'
$auditReceipt = Read-V7Evidence (Join-Path $auditDir 'v7_clock_audit.json') 'registry-private'
if ($auditReceipt.audit.prefit.status -ne 'completed') { throw 'Pre-fit census incomplete; do not fit' }

Assert-Headroom
& $torch -I -B $run --mode pilot @star --work-dir $strictDir
Assert-NativeExit 'strict registry CPU process'

Assert-Headroom
& $torch -I -B $run --mode pilot @star --work-dir $clockDir --clock-sensitivity
Assert-NativeExit 'clock-sensitivity registry CPU process'

$registered = @('kidney','living','thoracic90','thoracic365','liver','recovery','thoracic_cni','thoracic_transfer')
foreach ($work in @($strictDir,$clockDir)) {
    $receipt = Join-Path $work 'results_cpu_registry_v7.json'
    $r = Read-V7Evidence $receipt 'registry-private'
    if ($r.verification.input_identity.v6_manifest_sha256 -ne $auditReceipt.verification.input_identity.v6_manifest_sha256 -or
        $r.verification.input_identity.locked_family_folds_sha256 -ne $auditReceipt.verification.input_identity.locked_family_folds_sha256) {
        throw 'The private pilot does not replay the admission audit input lock'
    }
    & $py -I -B $publish --public $public --registry-cpu $receipt --out-dir (Join-Path $work 'publication-v7')
    Assert-NativeExit 'private publication'
    $rows = @($registered | ForEach-Object {
        $n = $_; $z = $r.cohorts.$n
        $risk = @('365','1825' | ForEach-Object {
            $h = $_; $v = $z.risk.$h
            if ($null -ne $v) { [ordered]@{days=[int]$h; ridge_auc=$v.ridge.auc; boost_auc=$v.boost.auc; net_auc=$v.ensemble.auc} }
        })
        [ordered]@{study=$n; status=$z.status; risk=$risk; source_calibrated_width_mg_dl=$z.source_calibrated.width_mg_dl;
                   target_calibrated_width_mg_dl=$z.target_calibrated.width_mg_dl}
    })
    [ordered]@{scope='registry-private'; stage='cpu'; status=$r.status; studies=$rows} |
        ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $work 'private-cpu-summary.json') -Encoding utf8
    if ($r.status -ne 'completed' -or @($rows | Where-Object { $_.status -ne 'measured' }).Count -gt 0) {
        Write-Warning 'Private CPU measurement incomplete; do not advance to A100'
    }
}
```

The checks above verify measurement and provenance, not performance. Inspect the private matched metrics on their declared support before any A100 decision. Keep the census counts, aggregate summary and all registry publications in the private folders.
