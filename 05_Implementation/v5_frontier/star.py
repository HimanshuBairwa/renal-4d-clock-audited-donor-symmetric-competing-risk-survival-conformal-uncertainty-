import gc
import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np

from .contracts import history
from .protocol import LAB_HORIZONS, STAR_LIMIT


@dataclass(frozen=True)
class ClinicalData:
    histories: list
    x: np.ndarray
    groups: np.ndarray
    time: np.ndarray
    cause: np.ndarray
    labs: np.ndarray
    domains: np.ndarray
    digest: str
    audit: dict


def select_people(ids, limit, seed):
    if not 1 <= limit <= STAR_LIMIT:
        raise ValueError("STAR pilot must select between 1 and 4000 people")
    p = set(ids)
    if "" in p:
        raise ValueError("unresolved STAR recipient key")
    return set(sorted(p, key=lambda v: (hashlib.sha256(f"v5:{seed}:{v}".encode()).digest(), v))[:limit])


def _summary(row):
    n, w = row.x.shape
    last = np.full(w, np.nan)
    for col in range(w):
        present = np.flatnonzero(np.isfinite(row.x[:, col]))
        if len(present):
            last[col] = row.x[present[-1], col]
    creat = np.flatnonzero(np.isfinite(row.x[:, 0]))
    if len(creat):
        c = row.x[creat, 0]
        ti = row.measured[creat]
        dt = ti[-1] - ti[0]
        slope = (c[-1] - c[0])*365./dt if dt > 0 else np.nan
        age, cmax, csd = row.landmark - row.available[creat[-1]], c.max(), c.std()
    else:
        slope = age = cmax = csd = np.nan
    nparts = [n, len(creat), row.landmark - row.available[-1], row.available[-1] - row.available[0]]
    return np.r_[last, nparts, slope, age, cmax, csd]


def load_star(path, limit, seed):
    import pandas as pd
    from cohort_audit import SHA, _days
    from landmark_builder import build

    path = Path(path)
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != SHA:
        raise ValueError("STAR release digest differs from the audited part002")
    cols = "PT_CODE TRR_ID_CODE TRR_FOL_ID_CODE PX_STAT GRF_STAT CREAT BMI EJFRAC FEV CHRONIC_DIAL RENAL_TX PX_STAT_DATE VAL_DT_TRF MEASUREMENT_DATE GRF_FAIL_DATE RETXDATE".split()
    chunks = []
    with zipfile.ZipFile(path, mode="r") as z:
        names = [m for m in z.namelist() if PurePosixPath(m).name == "THORACIC_FOLLOWUP_DATA.csv"]
        if len(names) != 1:
            raise ValueError("STAR requires one audited THORACIC follow-up member")
        take = None
        if limit is not None:
            with z.open(names[0], mode="r") as f:
                ids = (v for d in pd.read_csv(f, usecols=["PT_CODE"], dtype=str, keep_default_na=False, chunksize=25000)
                       for v in d.PT_CODE.unique())
                take = select_people(ids, limit, seed)
        with z.open(names[0], mode="r") as f:
            for raw in pd.read_csv(f, usecols=cols, dtype=str, keep_default_na=False, chunksize=25000):
                d = raw if take is None else raw.loc[raw.PT_CODE.isin(take)].copy()
                if d.empty:
                    continue
                d = d.rename(columns={"PT_CODE": "pt", "TRR_ID_CODE": "key", "TRR_FOL_ID_CODE": "form"})
                for src, dst in (("PX_STAT_DATE", "status_day"), ("VAL_DT_TRF", "val_day"),
                                 ("MEASUREMENT_DATE", "meas_day"), ("GRF_FAIL_DATE", "fail_day"), ("RETXDATE", "retx_day")):
                    d[dst] = _days(d.pop(src), "%d%b%Y:%H:%M:%S.%f" if dst == "val_day" else "%m/%d/%Y")
                for src, dst in (("CREAT", "creat"), ("BMI", "bmi"), ("EJFRAC", "ef"), ("FEV", "fev")):
                    value = pd.to_numeric(d.pop(src), errors="coerce")
                    d[dst] = value.where((value > 0) & np.isfinite(value)).astype("float32")
                day, val, meas = (d[c].to_numpy() for c in ("status_day", "val_day", "meas_day"))
                d["avail"] = np.where(np.isfinite(day) & np.isfinite(val), np.fmax(np.maximum(day, val), meas), np.nan)
                d["lag"] = d.avail - d.status_day
                d["dial"] = d.pop("CHRONIC_DIAL").map({"Y": 1., "N": 0.}).astype("float32")
                d["renal"] = d.pop("RENAL_TX").map({"Y": 1., "N": 0.}).astype("float32")
                chunks.append(d.drop(columns=["val_day", "meas_day"]))
    if not chunks:
        raise ValueError("no forms admitted to STAR")
    v = pd.concat(chunks, ignore_index=True)
    del chunks, raw, d
    if v.pt.eq("").any() or v.key.eq("").any() or v.groupby("key").pt.nunique().max() != 1:
        raise ValueError("unresolved STAR person/episode mapping")
    people_seen = v.pt.nunique()
    forms_seen = len(v)
    q, _ = build(v)
    origins = q.set_index("key").s
    end = q.set_index("key").end
    s = v.key.map(origins).to_numpy()
    last = v.key.map(end).to_numpy()
    day, available = v.status_day.to_numpy(), v.avail.to_numpy()
    valid = np.isfinite(day) & np.isfinite(available) & (day <= available)
    yes = (v.dial.to_numpy() == 1) | (v.renal.to_numpy() == 1)
    pre = valid & (day <= s) & (available <= s)
    prior = set(v.loc[pre & yes, "key"])
    primary = v.loc[valid & yes & (day > s) & (day <= last)].groupby("key").status_day.min()
    del s, last, valid, yes, day, available
    q = q.loc[~q.key.isin(prior)].sort_values(["s", "key"], kind="stable").drop_duplicates("pt").reset_index(drop=True)
    if q.empty:
        raise ValueError("no eligible STAR recipient landmarks")
    first = q.key.map(primary).fillna(np.inf).to_numpy()
    end, cause = q.end.to_numpy(), q.cause.to_numpy()
    tie = (cause > 0) & (first == end)
    es = (first < end) | ((first == end) & (cause == 0))
    time = np.where(es, first, end) - q.s.to_numpy()
    cause = np.where(es, 1, np.where(cause > 0, 2, 0)).astype(int)
    by_key = pd.Series(np.arange(len(q)), index=q.key)
    cols = ["creat", "bmi", "ef", "fev", "dial", "renal"]
    v = v.loc[v.key.isin(by_key.index), ["key", "form", "status_day", "avail", *cols]]
    v["pos"] = v.pop("key").map(by_key).astype(int)
    v = v.sort_values(["pos", "avail", "status_day", "form"], kind="stable")
    histories = [None] * len(q)
    summary = np.full((len(q), 14), np.nan)
    labs = np.full((len(q), len(LAB_HORIZONS)), np.nan)
    index, terminal = q.s.to_numpy(), q.end.to_numpy()
    for i, frames in v.groupby("pos", sort=False):
        day = frames.status_day.to_numpy()
        a = frames.avail.to_numpy()
        xx = frames[cols].to_numpy(np.float32)
        row = history(xx, day, a, index[i])
        if not len(row.x):
            raise ValueError("validated landmark has no causal prefix")
        histories[i] = row
        summary[i] = _summary(row)
        if not np.isfinite(summary[i, 0]):
            continue
        ok = np.isfinite(xx[:, 0]) & np.isfinite(day) & np.isfinite(a) & (day > index[i]) & (day <= terminal[i])
        for j, (h, tol) in enumerate(LAB_HORIZONS):
            eligible = np.flatnonzero(ok & (np.abs(day - index[i] - h) <= tol))
            if len(eligible):
                order = np.lexsort((eligible, a[eligible], day[eligible], np.abs(day[eligible]-index[i]-h)))
                labs[i, j] = xx[eligible[order[0]], 0]
    ef, fev = np.isfinite(summary[:, 2]), np.isfinite(summary[:, 3])
    domains = np.select([ef & ~fev, fev & ~ef, ef & fev], ["EF_only", "FEV_only", "both"], default="neither")
    groups = q.pt.to_numpy(str)
    audit = {"selected_people": int(people_seen), "loaded_forms": int(forms_seen), "eligible_people": len(groups),
             "history_forms": sum(len(h.x) for h in histories), "prior_positive_excluded_episodes": len(prior),
             "same_day_competing_ties": int(tie.sum()), "events": int((cause == 1).sum()),
             "competing": int((cause == 2).sum())}
    del v, q
    gc.collect()
    return ClinicalData(histories, summary, groups, time, cause, labs, domains, digest, audit)
