"""Offline public/synthetic contract probe for Renal-4D; no registry inputs."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'05_Implementation'))

from v7_sota.network import spline_basis, torch_horizon_probabilities
from v7_sota.release import HERE, _peak_rss_bytes, configurations, fingerprint, verify_frozen
from v7_sota.survival import rates_to_daily, uae_restricted_distribution
from v6_pan_optn.archives import sha256


def verify():
    start = perf_counter()
    torch.set_num_threads(1)
    checked = verify_frozen()
    n = checked['v4_files_verified']+sum(checked['v5_v6_files_verified'].values())
    if n!=120:
        raise AssertionError('unexpected frozen manifest total')
    legacy, cfg = configurations()
    r = np.random.default_rng(3).gamma(2.,.005,(20_000,3))
    totals = r.sum(1)
    expected = np.c_[np.exp(-totals),r/totals[:,None]*-np.expm1(-totals[:,None])]
    z = torch.tensor(np.c_[np.zeros(len(r)),rates_to_daily(r)][:,None])
    observed = torch_horizon_probabilities(z,torch.ones(len(z),1)).numpy()
    error = float(abs(expected-observed).max())
    knots = cfg['renal_4d']['spline_knots']
    basis_error = float(abs(spline_basis(np.linspace(0,knots[-1],2001),knots).sum(1)-1.).max())
    cap_error = float(abs(uae_restricted_distribution(np.full((1,len(legacy['uae_knots'])-1),.01),legacy['uae_knots']).sum()-1.))
    if max(error,basis_error,cap_error)>=1e-14:
        raise ArithmeticError('mass or spline partition error exceeds the arithmetic tolerance')
    return {'frozen_total':n,'code_sha256':fingerprint(),'protocol_sha256':sha256(HERE/'protocol.json'),
            'multinomial_max_error':error,'spline_partition_max_error':basis_error,'uae_mass_error':cap_error,
            'wall_seconds':perf_counter()-start,'peak_rss_bytes':_peak_rss_bytes()}


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['verify'])
    p.parse_args()
    print(json.dumps(verify(),sort_keys=True))
