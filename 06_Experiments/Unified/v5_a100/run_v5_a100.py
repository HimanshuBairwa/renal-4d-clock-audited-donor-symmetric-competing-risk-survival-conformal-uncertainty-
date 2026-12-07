import argparse
import gc
import json
import os
import sys
from pathlib import Path
from urllib.error import URLError

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.insert(0, str(ROOT / "05_Implementation"))

from v5_frontier.artifacts import blocked, code_digest, measured, report, v4_certificate, versions, write_report
from v5_frontier.protocol import ASSAY_PSEUDOCOUNT, COHORTS, COMPOSITIONS, SEED, STAR_KNOTS, STAR_LIMIT, UAE_KNOTS


def memory_mib():
    if os.name == "nt":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("size", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
                (key, ctypes.c_uint64) for key in ("total", "available", "page_total", "page_free", "virtual_total", "virtual_free", "extended")]

        x = MemoryStatus()
        x.size = ctypes.sizeof(x)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(x)):
            raise OSError("cannot query available host memory")
        return x.available // 2**20
    with Path("/proc/meminfo").open(encoding="ascii") as f:
        return next(int(s.split()[1])//1024 for s in f if s.startswith("MemAvailable:"))


def cpu_cohort(name, args):
    from v5_frontier.sources import load_composition, load_diagnosis, load_uae

    if name == "STAR" or name == "UAE":
        from v5_frontier.clinical_pilot import clinical_pilot
        if name == "STAR":
            from v5_frontier.star import load_star
            data = load_star(args.star_archive, args.star_limit, args.seed)
            knots, causes = STAR_KNOTS, 2
        else:
            data = load_uae()
            knots, causes = UAE_KNOTS, 1
        return measured(data.digest, {"audit": data.audit, **clinical_pilot(data, knots, causes, args.seed)})
    if name in COMPOSITIONS:
        from v5_frontier.composition_pilot import composition_lopo
        p, g, t, digest, focus = load_composition(name)
        return measured(digest, composition_lopo(p, g, t, focus, args.seed))
    from v5_frontier.diagnostic_pilot import nested_diagnosis
    data = load_diagnosis(name)
    return measured(data.digest, nested_diagnosis(data, args.seed, ASSAY_PSEUDOCOUNT))


def run_cohorts(args, names, gpu):
    from v5_frontier.sources import CohortBlocked

    pkg = versions()
    if gpu:
        import torch
        from v5_frontier.gpu_pipeline_torch import gpu_cohort, preflight
        preflight(args)
        pkg["cuda"] = torch.version.cuda
    else:
        v4_certificate(ROOT)
    payload = report("a100" if gpu else "cpu_pilot", args.seed, pkg, code_digest(ROOT))
    dest = args.output or HERE / ("results_a100.json" if gpu else "results_cpu.json")
    dest = dest.resolve()
    if dest.parent != HERE or dest.name in {"V4_ARTIFACTS.sha256"} or dest.suffix != ".json":
        raise ValueError("result must be a JSON file directly in v5_a100/")
    for name in names:
        start = memory_mib()
        try:
            if name in {"GSE142667", "GSE75693"}:
                row = blocked("missing_recipient_map")
            elif name == "STAR" and not args.star_archive.is_file():
                row = blocked("missing_archive")
            elif start < max(args.min_free_mib, 8192 if gpu and name == "STAR" else 0):
                row = blocked("memory_guard")
            else:
                row = gpu_cohort(name, args, payload["code_sha256"]) if gpu else cpu_cohort(name, args)
        except CohortBlocked:
            row = blocked("missing_recipient_map")
        except (URLError, TimeoutError, ConnectionError):
            row = blocked("network_unavailable")
        finally:
            gc.collect()
        payload["cohorts"][name] = row
        write_report(dest, payload)
        print(f"{name}: {row['status']}" + (f" ({row['reason']})" if row["reason"] else ""), flush=True)
    print(f"Wrote aggregate {dest.name}; [KIDPAN NOT SUPPLIED]", flush=True)


def main():
    parser = argparse.ArgumentParser(description="V5 aggregate-only renal research benchmark")
    parser.add_argument("--mode", choices=("smoke", "pilot", "train_a100", "a100"), required=True)
    parser.add_argument("--cohort", action="append", choices=COHORTS)
    parser.add_argument("--star-archive", type=Path, default=Path.home()/"Downloads/OPTN_STAR_CSV-20261129T043058Z-1-002.zip")
    parser.add_argument("--star-limit", type=int, default=STAR_LIMIT)
    parser.add_argument("--min-free-mib", type=int, default=560)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--require-torch", action="store_true")
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        parser.error("launch with python -I -B")
    if args.seed < 0 or args.seed >= 2**31 or not 1 <= args.star_limit <= STAR_LIMIT or args.min_free_mib < 400:
        parser.error("invalid RNG seed, STAR slice or memory admission floor")
    if args.mode == "smoke":
        from v5_frontier.smoke import run_smoke
        print(json.dumps(run_smoke(ROOT, args.require_torch, args.device), sort_keys=True))
        return
    gpu = args.mode in {"a100", "train_a100"}
    names = tuple(dict.fromkeys(args.cohort or COHORTS))
    if gpu and (args.device != "cuda" or args.seeds < 5 or args.checkpoint_dir is None):
        parser.error("A100 requires --device cuda, --seeds >=5 and an approved private --checkpoint-dir")
    run_cohorts(args, names, gpu)


if __name__ == "__main__":
    main()
