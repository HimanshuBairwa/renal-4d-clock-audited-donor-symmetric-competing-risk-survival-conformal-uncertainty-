from copy import deepcopy

import numpy as np

from .lanes import AUXILIARY, RENAL_TRAIN, require_primary_families
from .paired import paired_component_delta


ARMS = ('ABL_RENAL_ONLY', 'ABL_KIDNEY_FIRST', 'ABL_BALANCED')


def arm_config(cfg, arm):
    if arm not in ARMS:
        raise ValueError('unregistered ablation arm')
    out = deepcopy(cfg)
    priorities = out['renal_4d']['arm_priorities'][arm]
    out['registry']['ablation_arm'] = arm
    out['torch']['task_priorities'] = (None if priorities is None else dict(zip((*RENAL_TRAIN, *AUXILIARY), priorities, strict=True)))
    return out


def arm_families(arm):
    if arm not in ARMS:
        raise ValueError('unregistered ablation arm')
    return RENAL_TRAIN if arm == ARMS[0] else (*RENAL_TRAIN, *AUXILIARY)


def paired_arms(arms, *, n_boot, seed):
    """Only compare predictions on identical renal endpoint/ticket/weight arrays."""
    if set(arms) != set(ARMS):
        raise ValueError('exactly three locked arms are required')
    reference = arms[ARMS[-1]]
    if set(reference) != set(RENAL_TRAIN):
        raise ValueError('all registered renal endpoints are required for the ablation')
    result = {}
    for arm in ARMS[:-1]:
        candidate = arms[arm]
        require_primary_families(candidate)
        if set(candidate) != set(reference):
            raise ValueError('ablation must carry common renal validation endpoints')
        result[arm] = {}
        for name, (b, y, w, g) in reference.items():
            p, yi, wi, gi = candidate[name]
            if not all(np.array_equal(a, z) for a, z in zip((yi, wi, gi), (y, w, g))):
                raise ValueError('an ablation arm changed a renal denominator or component order')
            delta = paired_component_delta(p, b, y, w, g, n_boot=n_boot, seed=seed)
            ci = delta['brier_ci95']
            delta['verdict'] = ('not_determinable' if ci is None or ci[0] <= 0. <= ci[1]
                                else 'lower_brier' if ci[1] < 0. else 'higher_brier')
            result[arm][name] = delta
    return result
