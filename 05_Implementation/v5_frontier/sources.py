import csv
import gc
import gzip
import hashlib
import io
import re
import tarfile
from dataclasses import dataclass

import numpy as np

from .star import ClinicalData


class CohortBlocked(RuntimeError):
    pass


@dataclass(frozen=True)
class Diagnosis:
    x: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    digest: str
    counts: bool


def uae_eligible(time, event):
    time, event = np.asarray(time), np.asarray(event)
    if (time.shape != event.shape or not np.isfinite(time).all() or (time < 0).any() or
            not np.isin(event, [0, 1]).all() or ((time == 0) & (event != 0)).any()):
        raise ValueError("unexpected UAE survival schema")
    return time > 0


def fpkm_accession(name):
    match = re.fullmatch(r"(GSM\d+)_\d+(?:A_S\d+)?_FPKM\.txt\.gz", name)
    if not match:
        raise ValueError("unrecognized GSE131179 assay member")
    return match[1]


def load_uae():
    from public_sources import uae_data

    d, digest = uae_data()
    cols = ["AgeBaseline", "Gender", "HistoryDiabetes", "eGFRBaseline", "sBPBaseline", "BMIBaseline"]
    t = d.TimeToEventMonths.to_numpy(float)
    yy = d.EventCKD35.to_numpy(float)
    ok = uae_eligible(t, yy)
    if not d.StudyID.is_unique:
        raise ValueError("ambiguous UAE recipient grouping")
    y = yy[ok].astype(int)
    n = int(ok.sum())
    return ClinicalData([], d.loc[ok, cols].to_numpy(float), d.loc[ok, "StudyID"].to_numpy(str), t[ok], y,
                        np.empty((n, 0)), np.full(n, "UAE"), digest,
                        {"source_people": len(d), "eligible_people": n, "zero_time_excluded": int((~ok).sum()),
                         "events": int(y.sum()), "competing": 0})


def load_composition(name):
    from riemannian_ou import nominal, read_workbook, week_index

    if name in ("Yozgat_phase", "Yozgat_week"):
        clock, decode = ("phase_offset", nominal) if name == "Yozgat_phase" else ("week_index", week_index)
        p, g, t, _, audit = read_workbook(clock)
        focus = (decode("5D_1W"), decode("6D_1W"))
        return p, g, t, audit["sha256"], focus
    if name not in ("Gut", "Oral"):
        raise ValueError("unrecognized composition cohort")
    import pandas as pd
    from public_sources import join_microbiome, microbiome_members, xlsx_tables

    contents, _ = microbiome_members()
    _, columns, values = xlsx_tables(contents["01_metadata/Sample_metadata.xlsx"])[0]
    md = pd.DataFrame(values, columns=columns)
    if len(md) != 474 or not md["Sample ID"].is_unique or md.PatientID.nunique() != 144:
        raise ValueError("microbiome metadata content differs from audited record")
    raw = contents[f"02_taxonomic_profiles/{name.lower()}_species_relative_abundance.tsv"]
    p, g, t, _, audit = join_microbiome(md, raw, name)
    if audit["header_matches"] != {"Gut": 228, "Oral": 246}[name]:
        raise ValueError("microbiome assay/member count mismatch")
    digest = hashlib.sha256(contents["01_metadata/Sample_metadata.xlsx"] + raw).hexdigest()
    del contents, md, raw
    gc.collect()
    return p, g, t, digest, None


def _geo_matrix(accession, expression):
    import pandas as pd
    from public_sources import fetch

    base = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{accession[:-3]}nnn/{accession}/"
    data = fetch(f"{base}matrix/{accession}_series_matrix.txt.gz", 9_000_000 if expression else 500_000)
    out = {}
    frame = None
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as zipped, io.TextIOWrapper(zipped, encoding="utf-8-sig") as text:
        for line in text:
            if line.strip() == "!series_matrix_table_begin":
                if expression:
                    columns = {s: np.float32 for s in out["!Sample_geo_accession"]}
                    frame = pd.read_csv(text, sep="\t", comment="!", index_col=0, dtype=columns)
                break
            if line.startswith(("!Sample_geo_accession", "!Sample_characteristics_ch1\t")):
                key, *vals = next(csv.reader([line], delimiter="\t"))
                if key == "!Sample_characteristics_ch1":
                    parts = [s.split(":", 1) for s in vals]
                    tags = {s[0].strip().lower() for s in parts if len(s) == 2}
                    if len(tags) != 1 or any(len(s) != 2 for s in parts):
                        continue
                    key, vals = next(iter(tags)), [s[1].strip() for s in parts]
                if key in out:
                    raise ValueError("duplicate GEO sample metadata field")
                out[key] = vals
    ids = out.pop("!Sample_geo_accession")
    if len(ids) != len(set(ids)) or any(not re.fullmatch(r"GSM\d+", s) for s in ids):
        raise ValueError("invalid GEO specimen index")
    if expression and (frame is None or not frame.index.is_unique or list(frame.columns) != ids):
        raise ValueError("GEO expression/sample axes disagree")
    return base, ids, out, frame, hashlib.sha256(data).hexdigest()


def load_diagnosis(name):
    from public_sources import fetch

    if name in ("GSE142667", "GSE75693"):
        raise CohortBlocked("verified recipient grouping is unavailable")
    if name == "GSE230858":
        from geo_full_v4 import full_data

        logx, y, groups, _, audit = full_data(name)
        x = np.expm1(logx)
        if x.shape != (108, 828) or len(np.unique(groups)) != 108:
            raise ValueError("GSE230858 cohort manifest mismatch")
        digest = hashlib.sha256((audit["source_sha256"] + audit["metadata_sha256"]).encode()).hexdigest()
        return Diagnosis(x, y, groups, digest, True)
    if name == "GSE131179":
        import pandas as pd
        from geo_full_v4 import member_payload

        root, ids, meta, _, md = _geo_matrix(name, False)
        b = fetch(root + "suppl/GSE131179_RAW.tar", 14_000_000)
        rows = {}
        ids_set = set(ids)
        axis = None
        with tarfile.open(fileobj=io.BytesIO(b), mode="r:") as archive:
            for member in archive:
                gid = fpkm_accession(member.name)
                if not member.isfile() or gid in rows or gid not in ids_set:
                    raise ValueError("unrecognized GSE131179 assay member")
                frame = pd.read_csv(io.BytesIO(member_payload(archive, member)), sep="\t", index_col=0)
                if frame.shape[1] != 1 or not frame.index.is_unique:
                    raise ValueError("ambiguous GSE131179 transcript axes")
                if axis is None:
                    axis = frame.index.copy()
                if not axis.difference(frame.index).empty or not frame.index.difference(axis).empty:
                    raise ValueError("GSE131179 transcript axes differ across specimens")
                rows[gid] = frame.reindex(axis).iloc[:, 0].to_numpy(np.float32)
        if set(rows) != ids_set or len(ids) != 34:
            raise ValueError("GSE131179 sample manifest mismatch")
        diagnoses = np.asarray(meta["diagnosis"])
        if set(diagnoses) != {"Acute Cellular Rejection (ACR)", "Normal/Non Specific"}:
            raise ValueError("unknown GSE131179 biopsy label")
        y = (diagnoses == "Acute Cellular Rejection (ACR)").astype(int)
        return Diagnosis(np.stack([rows[s] for s in ids]), y, np.asarray(ids),
                         hashlib.sha256((hashlib.sha256(b).hexdigest()+md).encode()).hexdigest(), True)
    if name == "GSE275824":
        _, ids, meta, frame, digest = _geo_matrix(name, True)
        g = np.asarray(meta["patient"])
        m = np.array([float(s) if s != "NA" else np.nan for s in meta["bx_mvi_score"]])
        valid = np.isfinite(m)
        if len(ids) != 63 or len(g) != len(m) or len(np.unique(g)) != 22 or (g == "").any() or (m[valid] < 0).any():
            raise ValueError("GSE275824 biopsy manifest mismatch")
        return Diagnosis(frame.to_numpy(np.float32).T[valid], (m[valid] >= 2).astype(int), g[valid], digest, False)
    raise ValueError("unrecognized diagnostic cohort")
