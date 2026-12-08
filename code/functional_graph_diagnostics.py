"""Fixed pixel-graph edge universe for matched-control functional diagnostics."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def pixel_edge_universe(mask,paths,scale):
    mask=np.asarray(mask,dtype=bool)
    height,width=mask.shape
    foreground=np.flatnonzero(mask)
    path_flats=[]
    for path in paths:
        path=np.asarray(path,dtype=int)
        if path.ndim!=2 or path.shape[1]!=2 or np.any(path<0) or np.any(path>=[height,width]):
            raise ValueError('Paths must be in-bounds row,column arrays')
        if len(path)>1 and np.any(np.max(np.abs(np.diff(path,axis=0)),axis=1)>1):
            raise ValueError('Only stored eight-neighbor path steps are allowed')
        path_flats.append(path[:,0]*width+path[:,1])
    vertices=np.unique(np.concatenate([foreground,*path_flats]))
    mapping=np.full(height*width,-1,dtype=np.int32)
    mapping[vertices]=np.arange(len(vertices),dtype=np.int32)
    count=len(vertices)
    row,column=np.divmod(foreground,width)
    base=[]
    for dy,dx in ((0,1),(1,-1),(1,0),(1,1)):
        valid=(row+dy>=0)&(row+dy<height)&(column+dx>=0)&(column+dx<width)
        first=foreground[valid]
        last=(row[valid]+dy)*width+column[valid]+dx
        present=mask.ravel()[last]
        u,v=mapping[first[present]].astype(np.int64),mapping[last[present]].astype(np.int64)
        base.append(np.minimum(u,v)*count+np.maximum(u,v))
    base_keys=np.unique(np.concatenate(base))
    candidate_keys=[]
    for flat in path_flats:
        u,v=mapping[flat[:-1]].astype(np.int64),mapping[flat[1:]].astype(np.int64)
        keys=np.minimum(u,v)*count+np.maximum(u,v)
        candidate_keys.append(np.unique(keys[u!=v]))
    keys=np.unique(np.concatenate([base_keys,*candidate_keys]))
    u,v=keys//count,keys%count
    coordinates=np.column_stack(np.divmod(vertices,width))*np.asarray(scale)
    weights=np.linalg.norm(coordinates[u]-coordinates[v],axis=1)
    return {'vertices':vertices,'mapping':mapping,'u':u,'v':v,'weights':weights,'count':count,
            'base_edges':np.searchsorted(keys,base_keys),
            'candidate_edges':[np.searchsorted(keys,k) for k in candidate_keys]}


def selected_distances(graph,controls,chunk_size=32):
    controls=np.asarray(controls,dtype=int)
    if chunk_size<=0:raise ValueError('Positive distance chunk size required')
    output=np.empty((len(controls),len(controls)),dtype=float)
    for begin in range(0,len(controls),chunk_size):
        end=min(len(controls),begin+chunk_size)
        output[begin:end]=dijkstra(graph,directed=False,indices=controls[begin:end])[:,controls]
    return output


def endpoint_attached_distances(distances,offsets):
    distances=np.asarray(distances);offsets=np.asarray(offsets)
    if distances.shape!=(len(offsets),len(offsets)) or offsets.ndim!=1:
        raise ValueError('Aligned square distances and endpoint offsets required')
    if not np.isfinite(offsets).all() or np.any(offsets<0):
        raise ValueError('Endpoint offsets must be finite and nonnegative')
    output=distances+offsets[:,None]+offsets[None,:]
    np.fill_diagonal(output,0.)
    return output


def distances(universe,accepted,controls,chunk_size=None):
    active=np.zeros(len(universe['weights']),dtype=bool)
    active[universe['base_edges']]=True
    for index in accepted:
        active[universe['candidate_edges'][index]]=True
    u,v,w=universe['u'][active],universe['v'][active],universe['weights'][active]
    graph=csr_matrix((np.concatenate([w,w]),(np.concatenate([u,v]),np.concatenate([v,u]))),shape=(universe['count'],universe['count']))
    if chunk_size is not None:return selected_distances(graph,controls,chunk_size)
    return dijkstra(graph,directed=False,indices=np.asarray(controls))[:,controls]


def functional_losses(reference,baseline,after):
    reference,baseline,after=map(np.asarray,(reference,baseline,after))
    if not reference.shape==baseline.shape==after.shape or reference.ndim!=2 or reference.shape[0]!=reference.shape[1]:
        raise ValueError('Aligned square control distance matrices required')
    first,last=np.triu_indices(len(reference),1)
    ref,base,new=reference[first,last],baseline[first,last],after[first,last]
    if np.isnan(ref).any() or np.isnan(base).any() or np.isnan(new).any() or np.any(ref<0) or np.any(base<0) or np.any(new<0):
        raise ValueError('Nonnegative finite/infinite distances required')
    positive=np.isfinite(ref)&(ref>0)
    losses=np.zeros(len(ref))
    finite=positive & np.isfinite(new)
    losses[finite]=np.clip((np.minimum(base[finite],ref[finite])-new[finite])/ref[finite],0,1)
    negative=~np.isfinite(ref)
    added_false=negative & ~np.isfinite(base) & np.isfinite(new)
    losses[added_false]=1.
    before_error=np.ones(int(positive.sum()))
    after_error=before_error.copy()
    before_values,after_values,reference_values=base[positive],new[positive],ref[positive]
    keep=np.isfinite(before_values)
    before_error[keep]=np.minimum(1,np.abs(before_values[keep]-reference_values[keep])/reference_values[keep])
    keep=np.isfinite(after_values)
    after_error[keep]=np.minimum(1,np.abs(after_values[keep]-reference_values[keep])/reference_values[keep])
    return {'loss_vector':losses,'maximum_loss':float(losses.max()) if len(losses) else None,
            'positive_pairs':int(positive.sum()),'negative_pairs':int(negative.sum()),
            'new_false_reachable_pairs':int(added_false.sum()),
            'recovered_positive_pairs':int(np.count_nonzero(positive & ~np.isfinite(base) & np.isfinite(new))),
            'mean_distance_error_improvement':float(np.mean(before_error-after_error)) if len(before_error) else None}
