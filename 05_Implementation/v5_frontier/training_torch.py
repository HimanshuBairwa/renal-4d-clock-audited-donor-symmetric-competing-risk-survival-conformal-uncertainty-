import gc
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch


def fold_signature(code_digest, source_digest, indices, settings):
    h = hashlib.sha256(json.dumps((code_digest, source_digest, settings), sort_keys=True, allow_nan=False).encode())
    for ids in indices:
        array = np.asarray(ids, dtype="<i8")
        h.update(len(array).to_bytes(8, "little"))
        h.update(array.tobytes())
    return h.hexdigest()


def atomic_checkpoint(path, payload):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as f:
        tmp = Path(f.name)
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_checkpoint(path, identity):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["identity"] != identity:
        raise ValueError("checkpoint source, partition or run configuration mismatch")
    return state


def _accumulate(model, index, make, loss, micro, device, bf16):
    for i in range(0, len(index), micro):
        batch = make(index[i:i+micro])
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            value = loss(model, batch)
        if value.ndim != 1 or len(value) != len(index[i:i+micro]):
            raise ValueError("training loss must have one value per row")
        if not torch.isfinite(value).all():
            raise FloatingPointError("nonfinite per-row training loss")
        (value.sum()/len(index)).backward()


def fit(model, make, loss, size, *, device, epochs, effective, micro, lr, decay, bf16, seed, path, identity):
    if size <= 0 or not 1 <= micro <= effective or epochs <= 0:
        raise ValueError("training requires nonempty rows and valid batch schedule")
    device = torch.device(device)
    path = Path(path) if path is not None else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay, foreach=False, fused=False)
    start = retries = updates = 0
    current_micro = micro
    if path is not None and path.is_file():
        state = load_checkpoint(path, identity)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start, retries, updates, current_micro = (state[k] for k in ("epoch", "retries", "updates", "micro"))
        if not 0 <= start <= epochs or not 1 <= current_micro <= micro:
            raise ValueError("resume epoch or microbatch outside configured schedule")
        del state
    model.train()
    for epoch in range(start, epochs):
        torch.manual_seed(seed+epoch)
        order = np.random.default_rng(seed+epoch).permutation(size)
        for i in range(0, size, effective):
            ix = order[i:i+effective]
            cpu_rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
            while True:
                opt.zero_grad(set_to_none=True)
                try:
                    _accumulate(model, ix, make, loss, current_micro, device, bf16)
                    break
                except torch.OutOfMemoryError:
                    if device.type != "cuda" or current_micro == 1:
                        raise
                opt.zero_grad(set_to_none=True)
                current_micro = max(1, current_micro//2)
                retries += 1
                torch.set_rng_state(cpu_rng)
                torch.cuda.set_rng_state(cuda_rng, device)
                gc.collect()
                torch.cuda.empty_cache()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True, foreach=False)
            opt.step()
            updates += 1
        if path is not None:
            atomic_checkpoint(path, {"identity": identity, "model": model.state_dict(), "optimizer": opt.state_dict(),
                                     "epoch": epoch+1, "retries": retries, "updates": updates, "micro": current_micro})
    opt.zero_grad(set_to_none=True)
    model.eval()
    return {"updates": updates, "shortened_batches": retries, "micro": current_micro}
