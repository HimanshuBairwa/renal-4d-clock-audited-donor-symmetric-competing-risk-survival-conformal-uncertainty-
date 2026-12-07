import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import tempfile
from pathlib import Path

from .protocol import COHORTS

SCHEMA = "v5.frontier.1"
TRACKS = {"cpu_pilot", "a100"}
VERSIONS = {"python", "numpy", "scipy", "pandas", "scikit-learn", "numba", "torch", "cuda", "matplotlib", "pytest", "defusedxml"}
REASONS = {"missing_recipient_map", "network_unavailable", "missing_archive", "memory_guard"}
EXPECTED_V4 = "5deecf2d9eadef54b26bdf80fd61f0c528e5ad8dbb9b010e7efbd14524e29412"
V4_DOCS = {"Manuscript_Draft.md": "7a0f80f7d7d0356d8bff2251dc4760e0dcccfaed2f9a1f164ccbabf1d4c85f64",
           "Manuscript_Draft.tex": "d517fc327c7f47511e669baccbe5a101886aef9e537800110edec0600a68606b"}
STATIC_FIELDS = set("""
audit selected_people loaded_forms eligible_people source_people zero_time_excluded history_forms prior_positive_excluded_episodes same_day_competing_ties
 events competing raw proxy aipcw mean_lower_time positive_fraction attainable_coverage_low attainable_coverage_high
 supported_known effective_support ipcw_coverage_supported risk_auc_supported risk_brier_supported risk_supported
 selected_factors selected_regularizers creatinine day365 day730 transfer_730
 observations methods selected_powers fixed student dcp_pooled dcp_mondrian coverage finite mean_width mean_finite_width
 paired_width_delta paired_width_ci95 EF_only_to_FEV_only FEV_only_to_EF_only mean_calibration_ess unweighted estimated_shift
 people profiles features pairs persistence_tv lopo_tv paired_tv_delta paired_tv_delta_ci95 selected_counts
 directional_subject_coverage isotropic_subject_coverage full_simplex_folds directional_tv_envelope isotropic_tv_radius
 focus_people focus_paired_tv_delta focus_ci95 specimens positive auc_nested auc_ridge_c5 paired_auc_delta paired_auc_delta_ci95
 auc_ensemble auc_fold_mean candidate_auc_descriptive interaction_joint_semiaxis_mean ggn_jacobian_rank_mean
 seed_count outer_folds updates training_epochs selected_count heldout_bce sample_acceptance ensemble_auc prior_auc
 ggn_support_mean ggn_rank_mean mean_tv directional_coverage fixed_coverage ggn_support_min ggn_support_max
 cuda_peak_mib shortened_batches test_n parity_error quantile_pinball_mae
""".split())
DYNAMIC_FIELD = re.compile(r"(?:factor|ridge|power|persist|linear|fisher|huber|(?:log|native|clr)_(?:ridge|cosine|rbf|shrink)):[0-9]+(?:\.[0-9]+)?\Z")


def file_sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def v4_certificate(root):
    root = Path(root).resolve()
    mf = root / "06_Experiments/Unified/V4_ARTIFACTS.sha256"
    digest = file_sha(mf)
    if digest != EXPECTED_V4:
        raise ValueError("legacy v4 manifest digest differs")
    rows = mf.read_text("utf-8").splitlines()
    if len(rows) != 68:
        raise ValueError("unexpected v4 artifact count")
    for line in rows:
        rel, checksum = line.rsplit(":", 1)
        p = (root/rel).resolve()
        if not p.is_relative_to(root) or file_sha(p) != checksum:
            raise ValueError("legacy v4 artifact byte mismatch")
    for name, checksum in V4_DOCS.items():
        if file_sha(root/"08_Documentation"/name) != checksum:
            raise ValueError("legacy v4 manuscript byte mismatch")
    return digest, len(rows)


def code_digest(root):
    top = Path(root)
    files = sorted((top/"05_Implementation/v5_frontier").glob("*.py"))
    files += sorted((top/"06_Experiments/Unified/v5_a100").glob("*.py"))
    h = hashlib.sha256()
    for file in files:
        h.update(file.relative_to(top).as_posix().encode()+b"\x00"+file.read_bytes()+b"\x00")
    return h.hexdigest()


def versions():
    out = {"python": platform.python_version()}
    for k in sorted(VERSIONS-{"python", "cuda"}):
        try:
            out[k] = importlib.metadata.version(k)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def report(track, seed, packages, program_digest):
    return {"schema": SCHEMA, "track": track, "kidpan": "NOT_SUPPLIED", "seed": seed,
            "versions": packages, "code_sha256": program_digest, "cohorts": {}}


def measured(source, metrics):
    return {"status": "measured", "source_sha256": source, "metrics": metrics, "reason": None}


def blocked(reason):
    return {"status": "blocked", "source_sha256": None, "metrics": {}, "reason": reason}


def _digest(a):
    return isinstance(a, str) and re.fullmatch(r"[0-9a-f]{64}", a) is not None


def _metric_tree(x, depth=0):
    if depth > 5 or not isinstance(x, dict) or len(x) > 90:
        raise ValueError("aggregate metric tree exceeds its schema")
    for key, value in x.items():
        if key not in STATIC_FIELDS and not DYNAMIC_FIELD.fullmatch(key):
            raise ValueError("unknown aggregate metric name")
        if isinstance(value, dict):
            _metric_tree(value, depth+1)
        elif value is None:
            continue
        elif type(value) in (int, float) and math.isfinite(value):
            continue
        elif (key.endswith("ci95") and isinstance(value, list) and len(value) == 2 and
              all(type(z) in (int, float) and math.isfinite(z) for z in value) and value[0] <= value[1]):
            continue
        else:
            raise ValueError("nonaggregate or nonfinite metric")


def validate(payload):
    fields = {"schema", "track", "kidpan", "seed", "versions", "code_sha256", "cohorts"}
    if (not isinstance(payload, dict) or set(payload) not in (fields, fields | {"cohort_code_sha256"})
            or payload["schema"] != SCHEMA or payload["track"] not in TRACKS or payload["kidpan"] != "NOT_SUPPLIED"
            or type(payload["seed"]) is not int or not _digest(payload["code_sha256"])):
        raise ValueError("invalid v5 release envelope")
    v, cohorts = payload["versions"], payload["cohorts"]
    if (not isinstance(v, dict) or "python" not in v or not v.keys() <= VERSIONS or
            any(not isinstance(x, str) or not re.fullmatch(r"[0-9][0-9a-zA-Z.+-]{0,39}", x) for x in v.values()) or
            not isinstance(cohorts, dict) or not cohorts.keys() <= set(COHORTS)):
        raise ValueError("invalid release provenance")
    if "cohort_code_sha256" in payload:
        code = payload["cohort_code_sha256"]
        if (payload["track"] != "cpu_pilot" or not isinstance(code, dict) or code.keys() != cohorts.keys() or
                not all(_digest(x) for x in code.values()) or
                hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest() != payload["code_sha256"]):
            raise ValueError("invalid consolidated executable provenance")
    for name, row in cohorts.items():
        if (not isinstance(row, dict) or set(row) != {"status", "source_sha256", "metrics", "reason"} or
                row["status"] not in {"blocked", "measured"}):
            raise ValueError("invalid named cohort result")
        if row["status"] == "measured":
            if name in {"GSE142667", "GSE75693"} or not _digest(row["source_sha256"]) or row["reason"] is not None or not row["metrics"]:
                raise ValueError("measured cohort lacks an admitted source and metrics")
            _metric_tree(row["metrics"])
        elif row["source_sha256"] is not None or row["metrics"] != {} or row["reason"] not in REASONS:
            raise ValueError("blocked cohort may not contain data or results")
    return payload


def _unique_pairs(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate result key")
    return out


def read_report(path):
    path = Path(path)
    if path.stat().st_size > 250_000:
        raise ValueError("report exceeds the aggregate byte budget")
    return validate(json.loads(path.read_text("utf-8"), object_pairs_hook=_unique_pairs))


def atomic_text(path, text):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="\n", delete=False) as f:
        tmp = Path(f.name)
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_report(path, payload):
    data = json.dumps(validate(payload), allow_nan=False, indent=2, sort_keys=True)
    atomic_text(path, data+"\n")
