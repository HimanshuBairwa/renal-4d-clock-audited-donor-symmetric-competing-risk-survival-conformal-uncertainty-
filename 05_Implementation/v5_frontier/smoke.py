import ast
import importlib.util
from pathlib import Path

import numpy as np

from . import clinical, conformal, geometry, rashomon
from .artifacts import v4_certificate

CORE = {"clinical.py", "conformal.py", "contracts.py", "geometry.py", "rashomon.py"}
TORCH = {"clinical_torch.py", "geometry_torch.py", "conformal_torch.py", "rashomon_torch.py", "training_torch.py",
         "parity_torch.py", "gpu_pipeline_torch.py"}


def validate_ast(path):
    path = Path(path)
    tree = ast.parse(path.read_text("utf-8"), filename=path.name)
    compile(tree, path.name, "exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            includes = [x.name for x in node.names]
        elif isinstance(node, ast.ImportFrom):
            includes = [node.module or ""]
        else:
            includes = []
        if path.name in CORE and any(x.startswith("torch") or x.endswith("_torch") for x in includes):
            raise ValueError("Torch dependency in a pure CPU math kernel")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec"}:
            raise ValueError("dynamic evaluation prohibited in a v5 source module")
    return tree


def run_smoke(root, require_torch, device):
    root = Path(root)
    paths = set((root/"05_Implementation/v5_frontier").glob("*.py")) | set((root/"06_Experiments/Unified/v5_a100").glob("*.py"))
    if not (CORE | TORCH) <= {p.name for p in paths}:
        raise ValueError("v5 CPU/Torch implementation inventory incomplete")
    for f in sorted(paths):
        validate_ast(f)
    _, count = v4_certificate(root)
    s, f = clinical.curves(np.array([[[.1,.2]]]), [0., 2.], [0., 1., 2.])
    np.testing.assert_allclose(s + f.sum(axis=2), np.ones((1, 3)), atol=1e-14)
    q, _ = geometry.tv_median([[1.,0.], [.6,.4], [.2,.8]], [1.,1.,1.])
    np.testing.assert_allclose(q, [.6,.4], atol=1e-14)
    np.testing.assert_allclose(rashomon.GGN([[0.,1.,0.]], .2).solve([1.,0.,1.]), [5.,0.,5.], atol=1e-14)
    if conformal.split_quantile(np.arange(9), .1) != 8:
        raise AssertionError("conformal rank convention changed")
    result = {"cpu": "pass", "static_files": len(paths), "legacy_verified": count,
              "torch": "not installed: AST only", "kidpan": "NOT_SUPPLIED"}
    if importlib.util.find_spec("torch") is not None:
        from .parity_torch import parity

        result["torch"] = "pass"
        result["max_abs_delta"] = parity(device)
    elif require_torch:
        raise RuntimeError("Torch not installed in this interpreter; real parity was not run")
    return result
