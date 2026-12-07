import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"
sys.path.insert(0, str(ROOT/"05_Implementation"))

from v5_frontier.artifacts import atomic_text, read_report, v4_certificate, write_report
from v5_frontier.protocol import COHORTS
from v5_frontier.publish import consolidate, figures, latex, markdown


def main():
    parser = argparse.ArgumentParser(description="Render v5 only from schema-validated aggregate results")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cpu", type=Path)
    source.add_argument("--collect-cpu", action="store_true")
    parser.add_argument("--a100", type=Path)
    args = parser.parse_args()
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        parser.error("launch with python -I -B")
    v4_certificate(ROOT)
    cpu = consolidate([read_report(HERE/f"pilot_{n}.json") for n in COHORTS]) if args.collect_cpu else read_report(args.cpu)
    gpu = read_report(args.a100) if args.a100 is not None else None
    doc = ROOT/"08_Documentation/Manuscript_v5_Frontier.md"
    text = markdown(doc.read_text("utf-8"),cpu,gpu)
    tex = latex(text)
    figures(HERE,cpu,gpu)
    if args.collect_cpu:
        write_report(HERE/"results_cpu.json",cpu)
    atomic_text(doc,text)
    atomic_text(doc.with_suffix(".tex"),tex)
    v4_certificate(ROOT)
    print("Rendered v5 aggregate tables, LaTeX source and PNGs; [KIDPAN NOT SUPPLIED]")


if __name__ == "__main__":
    main()
