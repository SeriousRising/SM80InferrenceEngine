"""Bound host launch shapes by query tile and per-query visibility, independent of total history."""
from heapq import merge
from itertools import groupby
import numpy as np

Q_TILE = 32
EXPANDED_ROWS = 2048 * 32
MAP_WORDS = 2048 * 576 // 2


def batches(past, rows, heads):
    if not (0 <= past < past+rows <= 1048576 and heads in (32,64)):
        raise ValueError("invalid Hy4 query geometry")
    for first in range(0, rows, Q_TILE):
        count = min(Q_TILE, rows-first)
        end = past+first+count
        stride = min(end, 2048 if heads == 32 else 512)
        capacity = min(end, count*2048 if heads == 32 else 511+count)
        stripe = min(heads, EXPANDED_ROWS//capacity)
        if stripe < 1 or 1+capacity+count*stride > MAP_WORDS:
            raise ValueError("reuse tile exceeds the existing rank workspace")
        yield first, count, capacity, stride, stripe


def compact_map(past, first, count, capacity, stride, selected):
    rows = []
    for r in range(first, first+count):
        position = past+r
        if selected is None:
            slots = range(max(0, position-511), position+1)
        else:
            groups = selected[r][selected[r] >= 0]
            if len(groups) != min(512, position//4+1) or np.any(np.diff(groups)<=0) or groups[-1]!=position//4:
                raise ValueError("invalid chronological selected groups")
            slots = [4*int(g)+j for g in groups for j in range(4) if 4*int(g)+j <= position]
        rows.append(np.array(slots, dtype="i4"))
    positions = np.fromiter((key for key, _ in groupby(merge(*rows))), dtype="i4")
    if len(positions) > capacity:
        raise ValueError("union outside the checked stripe")
    compact = np.full((count,stride), -1, "i4")
    for i, slots in enumerate(rows):
        compact[i,:len(slots)] = np.searchsorted(positions, slots)
    return positions, compact, rows


def maximum_context():
    """Exercise disjoint 511-group selections, shared incomplete tails, and wrapped SWA."""
    end, rows = 1048576, 32
    past = end-rows
    groups = np.empty((rows,512),"i4")
    groups[:,:511] = np.arange(rows*511).reshape(rows,511)
    groups[:,-1] = np.arange(past,end)//4
    result = {}
    for heads, selection in ((32,groups),(64,None)):
        first,count,cap,stride,stripe = next(batches(past,rows,heads))
        slots, compact, visible = compact_map(past,first,count,cap,stride,selection)
        expected = np.union1d(np.arange(rows*511*4),np.arange(past,end)) if heads==32 else np.arange(past-511,end)
        if not np.array_equal(slots,expected):
            raise ValueError("incorrect maximal-context union")
        for i, v in enumerate(visible):
            expected_row = np.r_[np.arange(i*511*4,(i+1)*511*4),np.arange((past+i)//4*4,past+i+1)] if heads==32 else np.arange(past+i-511,past+i+1)
            if not np.array_equal(slots[compact[i,:len(v)]],expected_row):
                raise ValueError("incorrect maximal-context causal row")
        result[str(heads)] = dict(past=past,rows=rows,union=len(slots),capacity=cap,
                                  heads_per_stripe=stripe,head_stripes=(heads+stripe-1)//stripe,
                                  map_bytes=4*(1+cap+count*stride),expanded_bytes=2*cap*stripe*448)
    return result
