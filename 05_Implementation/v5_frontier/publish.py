import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from .artifacts import report, validate
from .protocol import COHORTS, COMPOSITIONS

BEGIN = "<!-- V5_METRICS_BEGIN -->"
END = "<!-- V5_METRICS_END -->"
LABEL = {"Yozgat_phase": "Yozgat (phase offset)", "Yozgat_week": "Yozgat (week index)"}
REASON = {"missing_recipient_map": "recipient map not verified", "network_unavailable": "public source unreachable",
          "missing_archive": "authorized STAR archive unavailable", "memory_guard": "host memory guard"}


def consolidate(parts):
    first = validate(parts[0])
    out = report("cpu_pilot", first["seed"], first["versions"], first["code_sha256"])
    code = {}
    for raw in parts:
        p = validate(raw)
        if p["track"] != "cpu_pilot" or p["seed"] != out["seed"] or p["versions"] != out["versions"]:
            raise ValueError("consolidation requires CPU track and consistent seed and environment")
        if out["cohorts"].keys() & p["cohorts"].keys():
            raise ValueError("duplicate cohort in CPU consolidation")
        for n, row in p["cohorts"].items():
            code[n] = p.get("cohort_code_sha256", {}).get(n, p["code_sha256"])
            out["cohorts"][n] = row
    out["cohort_code_sha256"] = code
    out["code_sha256"] = hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest()
    return validate(out)


def fmt(v):
    return "n/a" if v is None else str(v) if isinstance(v, int) else f"{v:.6f}"


def ci(v):
    return f"[{fmt(v[0])}, {fmt(v[1])}]" if v is not None else "n/a"


def _table(header, body):
    if not body:
        return "No eligible measurements in this release."
    row = lambda values: "| " + " | ".join(str(x) for x in values) + " |"
    return "\n".join([row(header), row(["---"]*len(header)), *(row(a) for a in body)])


def _admissions(payload):
    rows = []
    for name in COHORTS:
        row = payload["cohorts"].get(name)
        status = ("[A100 EXECUTION PENDING]" if payload["track"] == "a100" else "not run") if row is None else (
            "measured" if row["status"] == "measured" else REASON[row["reason"]])
        rows.append((LABEL.get(name, name), status))
    return _table(("Cohort", "Evidence status"), rows)


def _tables(payload):
    d = {n: row["metrics"] for n, row in payload["cohorts"].items() if row["status"] == "measured"}
    cpu = payload["track"] == "cpu_pilot"
    comp = []
    for n in COMPOSITIONS:
        if n not in d:
            continue
        x = d[n]
        selected = x["lopo_tv"] if cpu else x["mean_tv"]
        ab = (x["directional_subject_coverage"], x["isotropic_subject_coverage"]) if cpu else (x["directional_coverage"], x["fixed_coverage"])
        comp.append((LABEL.get(n,n), x["people"], fmt(selected), fmt(x["persistence_tv"]),
                     ci(x.get("paired_tv_delta_ci95")), fmt(ab[0]), fmt(ab[1]), fmt(x["directional_tv_envelope"])))
    diag = []
    for n, x in sorted(d.items()):
        if not n.startswith("GSE"):
            continue
        if cpu:
            diag.append((n,x["people"],x["features"],fmt(x["auc_nested"]),fmt(x["auc_ridge_c5"]),
                         fmt(x["auc_ensemble"]),ci(x["paired_auc_delta_ci95"])))
        else:
            diag.append((n,x["people"],x["features"],fmt(x["ensemble_auc"]),fmt(x["prior_auc"]),fmt(x["sample_acceptance"]),fmt(x["ggn_support_mean"])))
    diag_header = ("GEO", "People", "Features", "Nested", "Ridge", "Ensemble", "Delta 95% CI") if cpu else (
        "GEO", "People", "Features", "Rashomon", "Seed mean", "SGLD accepted", "GGN semiaxis")
    lb, lab, shifts = [], [], []
    for n, unit in (("STAR", "days"), ("UAE", "months")):
        if n not in d:
            continue
        x = d[n]
        for method in ("raw", "proxy", "aipcw"):
            if method not in x:
                continue
            v = x[method]
            lb.append((n, x["audit"]["eligible_people"], method, fmt(v["mean_lower_time"]), unit,
                       fmt(v["ipcw_coverage_supported"]), f"{fmt(v['attainable_coverage_low'])} to {fmt(v['attainable_coverage_high'])}",
                       fmt(x.get("risk_auc_supported"))))
        for h, v in sorted(x.get("creatinine", {}).items()):
            for method, b in sorted(v["methods"].items()):
                w = fmt(b["mean_width"]) if b["mean_width"] is not None else "unbounded"
                lab.append((h, method, v["observations"], b["finite"], fmt(b["coverage"]), w,
                            ci(b.get("paired_width_ci95"))))
        for direction, case in sorted(x.get("transfer_730", {}).items()):
            for method in ("unweighted", "estimated_shift"):
                b = case[method]
                shifts.append((direction.replace("_only", "-only").replace("_to_", " to "), method,
                               case["observations"],b["finite"],fmt(b["coverage"]),
                               "unbounded" if b["mean_width"] is None else fmt(b["mean_width"]),fmt(case["mean_calibration_ess"])))
    blocks = [
        ("Cohort admission", _admissions(payload)),
        ("Composition: TV loss and simultaneous coverage", _table(
            ("Cohort", "People", "TV", "Persistence", "Delta 95% CI", "Dir. cover", "Fixed cover", "TV envelope"), comp)),
        ("Diagnosis: held-out AUROC and local support", _table(diag_header, diag)),
        ("Lower time and observed support", _table(
            ("Cohort", "People", "Method", "Mean", "Unit", "IPCW cover", "Attainable cover", "Risk AUC"), lb)),
        ("Creatinine: same-fold intervals", _table(
            ("Horizon", "Method", "Labs", "Finite", "Coverage", "Width mg/dL", "Paired width 95% CI"), lab)),
    ]
    if shifts:
        blocks.append(("730-day phenotype transfer (estimated weights)", _table(
            ("Direction", "Method", "Labs", "Finite", "Coverage", "Width mg/dL", "Calibration ESS"), shifts)))
    return "\n\n".join(f"### {title}\n\n{tab}" for title, tab in blocks)


def _figure_specs(cpu, gpu):
    out = []
    for role, p in (("cpu",cpu), ("a100",gpu)):
        if p is None:
            continue
        comp, diag = [], []
        for name, r in p["cohorts"].items():
            if r["status"] != "measured":
                continue
            d = r["metrics"]
            if name in COMPOSITIONS and "persistence_tv" in d:
                delta = d["paired_tv_delta"] if role == "cpu" else d["mean_tv"]-d["persistence_tv"]
                comp.append((LABEL.get(name,name), delta, d.get("paired_tv_delta_ci95")))
            if name.startswith("GSE") and ((role == "cpu" and "paired_auc_delta" in d) or "ensemble_auc" in d):
                delta = d["paired_auc_delta"] if role == "cpu" else d["ensemble_auc"]-d["prior_auc"]
                diag.append((name,delta,d.get("paired_auc_delta_ci95")))
        cap = "CPU pilot" if role == "cpu" else "A100 run"
        if comp:
            out.append((f"v5_{role}_composition.png", f"{cap}: compositional forecast error", "TV difference vs. persistence", comp))
        if diag:
            out.append((f"v5_{role}_diagnostic.png", f"{cap}: diagnostic discrimination", "AUROC difference vs. matched reference", diag))
    return out


def markdown(source, cpu, gpu):
    if validate(cpu)["track"] != "cpu_pilot" or (gpu is not None and validate(gpu)["track"] != "a100"):
        raise ValueError("CPU and A100 release track mismatch")
    if source.count(BEGIN) != 1 or source.count(END) != 1 or source.index(BEGIN) > source.index(END):
        raise ValueError("missing or ambiguous publication markers")
    text = "### CPU pilot evidence\n\n" + _tables(cpu)
    text += "\n\nIntervals marked unbounded include all admissible upper values. IPCW coverage uses fitted weights on supported known outcomes; it is not an oracle population guarantee."
    if cpu.get("cohort_code_sha256"):
        text += " Each cohort retains its original executable digest in the consolidated aggregate."
    text += "\n\n### A100 evaluation\n\n" + ("[A100 EXECUTION PENDING]" if gpu is None else _tables(gpu))
    for name, title, _, _ in _figure_specs(cpu, gpu):
        text += f"\n\n![{title}](../06_Experiments/Unified/v5_a100/{name})"
    start, tail = source.split(BEGIN)
    _, stop = tail.split(END)
    return f"{start}{BEGIN}\n\n{text}\n\n{END}{stop}"


_TRANS = str.maketrans({"&":r"\&", "%":r"\%", "#":r"\#", "$":r"\$", "_":r"\_", "{":r"\{", "}":r"\}",
                        "\\":r"\textbackslash{}", "~":r"\textasciitilde{}", "^":r"\textasciicircum{}",
                        "–":"--", "—":"---", "≤":r"\ensuremath{\le}", "≥":r"\ensuremath{\ge}", "α":r"\ensuremath{\alpha}"})


def _tex_inline(text):
    p = re.split(r"(\[@[\w; @]+\]|`[^`]+`)",text)
    return "".join(r"\cite{"+",".join(re.findall(r"@(\w+)",s))+"}" if s.startswith("[@") else
                   r"\nolinkurl{"+s[1:-1]+"}" if s.startswith("`") and s.endswith("`") else s.translate(_TRANS) for s in p)


def latex(source):
    lines = source.splitlines()
    if not lines or not lines[0].startswith("# "):
        raise ValueError("manuscript requires a title heading")
    out = [r"\documentclass[conference]{IEEEtran}", r"\usepackage{graphicx,cite,url,booktabs}",
           r"\begin{document}", r"\title{"+_tex_inline(lines[0][2:])+"}", r"\maketitle"]
    table_title = "Aggregate results"
    abstract = False
    j = 1
    while j < len(lines):
        s = lines[j]
        j += 1
        if s.startswith("<!--"):
            continue
        if s == "## Abstract":
            out.append(r"\begin{abstract}")
            abstract = True
        elif s.startswith(("## ","### ")):
            if abstract:
                out.append(r"\end{abstract}")
                abstract = False
            table_title = re.sub(r"^[IVX]+\. |^[A-Z]\. ", "", s.lstrip("# "))
            out.append((r"\subsection{" if s.startswith("### ") else r"\section{")+_tex_inline(table_title)+"}")
        elif s.startswith("| "):
            cells = lambda x: [z.strip() for z in x.strip().strip("|").split("|")]
            header = cells(s)
            out.extend([r"\begin{table*}[t]",r"\centering",r"\caption{"+_tex_inline(table_title)+"}", r"\small",
                        r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l"+"c"*(len(header)-1)+"}",r"\toprule",
                        " & ".join(map(_tex_inline, header))+r"\\",r"\midrule"])
            j += 1
            while j < len(lines) and lines[j].startswith("| "):
                row = cells(lines[j])
                if len(row) != len(header):
                    raise ValueError("inconsistent aggregate table")
                out.append(" & ".join(map(_tex_inline,row))+r"\\")
                j += 1
            out.extend([r"\bottomrule",r"\end{tabular}}",r"\end{table*}"])
        elif s.startswith("!["):
            match = re.fullmatch(r"!\[([^]]+)\]\((\.\./06_Experiments/Unified/v5_a100/v5_[a-z0-9_]+\.png)\)",s)
            if not match:
                raise ValueError("figure outside generated publication inventory")
            out.extend([r"\begin{figure}[t]", r"\centering",r"\includegraphics[width=\columnwidth]{"+match[2]+"}",
                        r"\caption{"+_tex_inline(match[1])+". Intervals, when shown, are paired recipient-bootstrap percentiles.}",r"\end{figure}"])
        else:
            out.append(_tex_inline(s))
    if abstract:
        out.append(r"\end{abstract}")
    out.extend([r"\bibliographystyle{IEEEtran}",r"\bibliography{../09_References/References_v5}",r"\end{document}"])
    return "\n".join(out)+"\n"


def figures(path, cpu, gpu):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    for filename, title, xlabel, rows in _figure_specs(cpu, gpu):
        fig, ax = plt.subplots(figsize=(5.8, 2.0+.30*len(rows)), layout="constrained", facecolor="#fcfcfb")
        ax.set_facecolor("#fcfcfb")
        ax.axvline(0, color="#777777", lw=1, ls="--", zorder=0)
        for i,(name, delta, bounds) in enumerate(rows):
            if bounds is not None:
                ax.hlines(i,bounds[0],bounds[1],color="#2a78d6",lw=1.4)
            ax.plot(delta,i,"o",ms=7,mec="#fcfcfb",mew=1,mfc="#2a78d6",zorder=2)
        ax.set_yticks(range(len(rows)),[row[0] for row in rows])
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        ax.set_title(title,loc="left",fontsize=12)
        ax.spines[["right","top","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
        with NamedTemporaryFile(dir=path, suffix=".png",delete=False) as file:
            tmp = Path(file.name)
        try:
            fig.savefig(tmp,dpi=300,format="png",facecolor=fig.get_facecolor())
            os.replace(tmp,path/filename)
        finally:
            plt.close(fig)
            tmp.unlink(missing_ok=True)
