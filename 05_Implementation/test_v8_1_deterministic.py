"""Deterministic accelerator-path checks; all tensors are synthetic."""
from importlib import import_module
import os

import pytest


def _torch():
    return import_module('torch') if os.environ.get('V7_REQUIRE_TORCH') == '1' else pytest.importorskip('torch')


@pytest.fixture(params=['cpu', 'cuda'])
def device(request, monkeypatch):
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch = _torch()
    kind = request.param
    if kind == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    enabled, warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield kind
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn)


def _cif_reference(logits, duration):
    torch = _torch()
    survival = torch.ones_like(duration[..., 0])
    risk = torch.zeros_like(logits[..., 0, 1:] * 0.)
    for b in range(logits.shape[-2]):
        cause = logits[..., b, 1:]
        active = torch.isfinite(cause).any(dim=-1, keepdim=True)
        safe = torch.where(active, cause, 0.)
        total = torch.where(active[..., 0], torch.nn.functional.softplus(safe.logsumexp(-1)), 0.)
        lp = -duration[..., b] * total
        risk = risk + (survival * -lp.expm1())[..., None] * safe.softmax(-1)
        survival = survival * lp.exp()
    return risk, survival


@pytest.mark.parametrize('precision,tolerance', [('float64', 1.e-13), ('float32', 1.e-6)])
def test_cif_forward_backward_without_floating_cumsum(device, monkeypatch, precision, tolerance):
    torch = _torch()
    from v7_sota.network import torch_cif, torch_horizon_probabilities

    g = torch.Generator().manual_seed(19)
    x = (torch.rand((3, 2, 16, 3), generator=g, dtype=getattr(torch, precision)) * 11. - 9.).to(device)
    x[:, 0, 4:7, 2] = -torch.inf
    x[2, :, :, 1:] = -torch.inf
    x.requires_grad_()
    duration = (torch.rand((3, 2, 16), generator=g, dtype=x.dtype) * 20.).to(device)
    duration[0, 1, 7:] = 0.
    duration.requires_grad_()
    expected, survival = _cif_reference(x, duration)

    def forbid(*args, **kwargs):
        pytest.fail('floating cumsum is not allowed in deterministic CUDA CIF')

    monkeypatch.setattr(torch, 'cumsum', forbid)
    got = torch_cif(x, duration)
    state = torch_horizon_probabilities(x, duration)
    torch.testing.assert_close(got, expected, rtol=0, atol=tolerance)
    torch.testing.assert_close(state, torch.cat((survival[..., None], expected), dim=-1), rtol=0, atol=tolerance)
    torch.testing.assert_close(state.sum(-1), torch.ones_like(survival), rtol=0, atol=tolerance)
    weights = x.new_tensor([.7, -.2])
    grad_got = torch.autograd.grad((got * weights).sum(), (x, duration))
    grad_expected = torch.autograd.grad((expected * weights).sum(), (x, duration))
    for actual, ref in zip(grad_got, grad_expected):
        torch.testing.assert_close(actual, ref, rtol=0, atol=tolerance)


def test_cif_accumulates_quantized_inputs_in_fp32_under_autocast(device):
    torch = _torch()
    from v7_sota.network import torch_cif, torch_horizon_probabilities

    if not torch.amp.autocast_mode.is_autocast_available(device):
        pytest.skip('autocast unavailable')
    if device == 'cuda' and not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip('native CUDA BF16 unavailable')
    x = torch.linspace(-9., -3.75, 96, device=device).reshape(2, 16, 3).bfloat16().requires_grad_()
    d = torch.linspace(.5, 17., 32, device=device).reshape(2, 16).bfloat16()
    with torch.autocast(device, dtype=torch.bfloat16):
        cif = torch_cif(x, d)
        state = torch_horizon_probabilities(x, d)
    ref, s = _cif_reference(x.float(), d.float())
    torch.testing.assert_close(cif, ref, rtol=0, atol=1.e-6)
    torch.testing.assert_close(state, torch.cat((s[..., None], ref), dim=-1), rtol=0, atol=1.e-6)
    # The derivative at the BF16 input must equal the reference rounded back to BF16.
    torch.testing.assert_close(torch.autograd.grad(cif.sum(), x)[0], torch.autograd.grad(ref.sum(), x)[0],
                               rtol=0, atol=0)


def test_family_residual_routes_gradients_only_to_present_stems(device):
    torch = _torch()
    from v7_sota.network import FamilyResidual

    torch.manual_seed(8)
    layer = FamilyResidual((2, 4, 2, 0), 4, {'kind': 'periodic', 'frequencies': 3,
                                           'frequency_std': .15}).to(device=device, dtype=torch.float64)
    task = torch.tensor([1, 0, 1, 3, 0], device=device)
    x = torch.rand((len(task), 4), device=device, dtype=torch.float64, requires_grad=True)
    base = torch.randn_like(x, requires_grad=True)
    params = (base, x, *layer.parameters())
    # Independent row loop and no index-copy/scatter in the reference.
    expected = torch.stack([b + layer.stems[str(t)](a[:layer.widths[t]]) if t in (0, 1) else b
                            for a, b, t in zip(x, base, task.tolist())])
    actual = layer(base, task, x)
    probe = torch.arange(actual.numel(), device=device, dtype=actual.dtype).reshape_as(actual) / 10.
    torch.testing.assert_close(actual, expected, rtol=0, atol=1.e-13)
    for got, ref in zip(torch.autograd.grad((actual * probe).sum(), params, allow_unused=True),
                        torch.autograd.grad((expected * probe).sum(), params, allow_unused=True)):
        if ref is None:
            assert got is None  # AdamW must not decay an absent stem
        else:
            torch.testing.assert_close(got, ref, rtol=0, atol=1.e-13)


def test_horizon_weighting_and_gradients_for_sparse_task_labels(device):
    torch = _torch()
    from v7_sota.network import _horizon_penalty

    p = torch.tensor([[[.2, .6, .2], [.1, .4, .5]], [[.7, .2, .1], [.2, .5, .3]],
                      [[.3, .4, .3], [.2, .4, .4]], [[.4, .45, .15], [.3, .2, .5]]],
                     dtype=torch.float64, device=device, requires_grad=True)
    task = torch.tensor([5, 0, 5, 0], device=device)
    y = torch.tensor([[1, 2], [0, -1], [0, 2], [2, 0]], device=device)
    w = p.new_tensor([[1., 2.], [3., 0.], [0., 1.], [1., 1.]])
    loss = _horizon_penalty(p, task, y, w, {'crnll_aux': .15, 'brier_aux': 0., 'rank_aux': 0.})
    expected = -.15 / 4 * (p[0, 0, 1].log() + (2*p[0, 1, 2].log() + p[2, 1, 2].log())/3
                          + (3*p[1, 0, 0].log() + p[3, 0, 2].log())/4 + p[3, 1, 0].log())
    torch.testing.assert_close(loss, expected, rtol=0, atol=1.e-13)
    a, = torch.autograd.grad(loss, p)
    b, = torch.autograd.grad(expected, p)
    torch.testing.assert_close(a, b, rtol=0, atol=1.e-13)


def test_cuda_unavailability_stops_before_registry_admission(tmp_path):
    import subprocess
    import sys
    from v7_sota.release import HERE

    torch = _torch()
    if torch.cuda.is_available():
        pytest.skip('requires a host without CUDA')
    missing = str(tmp_path / 'no-input')
    completed = subprocess.run([sys.executable, '-I', '-B', str(HERE / 'run_v7.py'), '--mode', 'train_a100',
                                '--device', 'cuda', '--bf16', '--seeds', '5', '--no-public', '--renal-only',
                                '--star-archives', *([missing] * 4), '--audit-zip', missing, '--v6-cache', missing,
                                '--work-dir', str(tmp_path / 'never-created')], capture_output=True, text=True, timeout=60)
    assert completed.returncode != 0 and 'CUDA unavailable' in completed.stderr, completed.stderr
    assert not list(tmp_path.iterdir())


def test_sota_preflight_runs_full_cpu_bf16_step(monkeypatch):
    torch = _torch()
    from v7_sota import network, training
    from v7_sota.release import configurations

    observed = set()
    for typ in (network.PeriodicNumeric, network.FamilyResidual, network.DecayedAttention, network.AdditivePLE):
        original = typ.forward

        def tracked(self, *args, _typ=typ, _call=original, **kwargs):
            if torch.is_grad_enabled() and torch.is_autocast_enabled('cpu'):
                observed.add(_typ.__name__)
            return _call(self, *args, **kwargs)

        monkeypatch.setattr(typ, 'forward', tracked)
    enabled, warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        report = training.preflight('cpu', True, configurations()[1])
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn)
    assert observed == {'PeriodicNumeric', 'FamilyResidual', 'DecayedAttention', 'AdditivePLE'}
    assert report['bf16_verified'] and report['checkpoint_replay']
    assert report['sota_tabm_step_verified']
