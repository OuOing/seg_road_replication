"""Monotone source-indicator screening for nested proxy labels.

The arithmetic follows a CRC-style finite-sample correction. Its use here does
not establish exchangeability or real-world truth, and claims no risk guarantee.
"""

import numpy as np


GRID=tuple(round(i/20,2) for i in range(21))


def loss_bounds(scores,lower,upper,groups,sources,threshold):
    scores=np.asarray(scores,dtype=float)
    lower,upper=np.asarray(lower),np.asarray(upper)
    groups=np.asarray(groups)
    if any(a.ndim!=1 for a in (scores,lower,upper,groups)):
        raise ValueError('One-dimensional candidate arrays required')
    if not len(scores)==len(lower)==len(upper)==len(groups):
        raise ValueError('Aligned candidate arrays required')
    if not sources or len(set(sources))!=len(sources) or not set(groups)<=set(sources):
        raise ValueError('Explicit unique source denominator required')
    if not np.isfinite(scores).all() or np.any((scores<0)|(scores>1)):
        raise ValueError('Scores must be finite and in [0,1]')
    if np.any(~np.isin(lower,[0,1])) or np.any(~np.isin(upper,[0,1])) or np.any(lower>upper):
        raise ValueError('Nested binary proxy labels required')
    if not np.isfinite(threshold) or not 0<=threshold<=1:
        raise ValueError('Threshold must be in [0,1]')
    accepted=scores>threshold
    false_min=accepted & (upper==0)
    false_max=accepted & (lower==0)
    flags_min=[int(np.any(false_min & (groups==source))) for source in sources]
    flags_max=[int(np.any(false_max & (groups==source))) for source in sources]
    n=int(accepted.sum())
    return {'threshold':threshold,'accepted':n,'eligible_candidates':len(scores),'sources':list(sources),
            'accepted_sources':int(sum(np.any(accepted & (groups==s)) for s in sources)),
            'false_count_min':int(false_min.sum()),'false_count_max':int(false_max.sum()),
            'false_fraction_min':float(false_min.sum()/n) if n else None,
            'false_fraction_max':float(false_max.sum()/n) if n else None,
            'source_loss_min':flags_min,'source_loss_max':flags_max,
            'mean_source_loss_min':float(np.mean(flags_min)),'mean_source_loss_max':float(np.mean(flags_max)),
            'crc_style_corrected_upper':(sum(flags_max)+1)/(len(sources)+1)}


def calibrate(scores,lower,upper,groups,sources,alpha=.1):
    if not 0<alpha<1:
        raise ValueError('Alpha must be strictly between zero and one')
    records=[loss_bounds(scores,lower,upper,groups,sources,t) for t in GRID]
    for first,second in zip(records,records[1:]):
        if np.any(np.array(second['source_loss_max'])>np.array(first['source_loss_max'])):
            raise AssertionError('Fixed source loss must decrease with threshold')
    passing=[r for r in records if r['crc_style_corrected_upper']<=alpha]
    selected=passing[0] if passing else records[-1]
    return {'alpha':alpha,'grid':list(GRID),'selected':selected,'all_thresholds':records,
            'selection':'first_passing_fixed_grid_threshold' if passing else 'known_zero_acceptance_fallback',
            'repair_gate':selected['accepted']>=20 and selected['accepted_sources']>=3,
            'risk_guarantee_claimed':False,'target':'Any accepted strict-proxy-negative candidate within a source'}
