"""Exact effects for a single bridge between previously separate components."""
import numpy as np


def cross_bridge_effect(reference,new_distance):
    reference=np.asarray(reference,dtype=float);new_distance=np.asarray(new_distance,dtype=float)
    if reference.shape!=new_distance.shape or reference.ndim!=2:raise ValueError('Aligned cross-component matrices required')
    if np.isnan(reference).any() or np.any(reference<0) or not np.isfinite(new_distance).all() or np.any(new_distance<0):raise ValueError('Invalid distances')
    positive=np.isfinite(reference)&(reference>0);negative=~np.isfinite(reference)
    ref=reference[positive];new=new_distance[positive]
    shortening=np.clip(1-new/ref,0,1)
    return {'observed_pairs':int(reference.size),'recovered_positive_pairs':int(positive.sum()),
            'new_false_reachable_pairs':int(negative.sum()),
            'maximum_shortening_loss':float(shortening.max()) if len(shortening) else 0.,
            'positive_pair_error_reduction_sum':float(np.maximum(0,1-np.abs(new-ref)/ref).sum()),
            'observable':bool(reference.size)}
