"""Experimental exact top-512 tree for QSA. Each leaf owns 2,048 score blocks."""

from dataclasses import dataclass

import triton
import triton.language as tl

from kernels.qsa.qsa import _ordered_bits


TOP_K = 512
RATIO = 4
PACKED = TOP_K * RATIO + RATIO
TILE = 2048
MAX_SCORES = 65536
LEAF_WARPS = 8
JOIN_WARPS = 4
STAGES = 3


@triton.jit
def _tile_topk(scores, score_stride, positions, runs, run_stride,
               TILE_SIZE: tl.constexpr, K: tl.constexpr, COMPRESS: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    visible = (tl.load(positions + row) + 1) // COMPRESS
    if visible > K and tile * TILE_SIZE < visible:
        column = tile * TILE_SIZE + tl.arange(0, TILE_SIZE)
        live = column < visible
        score = tl.load(scores + row * score_stride + column, mask=live, other=0.0)
        key = _ordered_bits(score).to(tl.int64) + 2147483648
        # Keep the score order, break ties by reversed index and reserve zero for an absent lane.
        ranked = ((key << 16) | (65535 - column).to(tl.int64)) + 1
        best = tl.topk(tl.where(live, ranked, 0), K)
        tl.store(runs + (row * run_stride + tile) * K + tl.arange(0, K), best)


@triton.jit
def _merge_topk(source, source_stride, row, pair, lane, has_right, K: tl.constexpr):
    base = (row * source_stride + 2 * pair) * K
    left = tl.load(source + base + lane)
    right = tl.load(source + base + 2 * K - 1 - lane, mask=has_right, other=0)
    # Concatenating the descending left and reversed right gives a bitonic sequence.
    # The first compare-exchange step puts the best K in the maxima half.
    return tl.maximum(left, right)


@triton.jit
def _join_runs(positions, source, source_stride, target, target_stride, span,
               K: tl.constexpr, COMPRESS: tl.constexpr):
    row = tl.program_id(0)
    pair = tl.program_id(1)
    visible = (tl.load(positions + row) + 1) // COMPRESS
    if visible > K and 2 * pair * span < visible:
        lane = tl.arange(0, K)
        has_right = (2 * pair + 1) * span < visible
        best = _merge_topk(source, source_stride, row, pair, lane, has_right, K)
        if has_right:
            best = tl.sort(best, descending=True)
        tl.store(target + (row * target_stride + pair) * K + lane, best)


@triton.jit
def _pack_selection(positions, source, source_stride, output, span,
                    K: tl.constexpr, COMPRESS: tl.constexpr):
    row = tl.program_id(0)
    position = tl.load(positions + row)
    visible = (position + 1) // COMPRESS
    out = output + row * (K * COMPRESS + COMPRESS)
    lane = tl.arange(0, K)
    if visible <= K:
        for member in tl.static_range(COMPRESS):
            token = lane * COMPRESS + member
            tl.store(out + token, tl.where(token <= position, token, -1))
        count = position + 1
    else:
        best = _merge_topk(source, source_stride, row, 0, lane, visible > span, K)
        block = 65535 - ((best - 1).to(tl.int32) & 65535)
        block = tl.sort(block)
        for member in tl.static_range(COMPRESS):
            tl.store(out + lane * COMPRESS + member, block * COMPRESS + member)
        count = K * COMPRESS + position + 1 - visible * COMPRESS
    tail = tl.arange(0, COMPRESS)
    token = K * COMPRESS + tail
    tl.store(out + token, tl.where(token < count, visible * COMPRESS + tail, -1),
             mask=tail < COMPRESS - 1)
    tl.store(out + K * COMPRESS + COMPRESS - 1, count)


@dataclass(frozen=True)
class SelectorPlan:
    """One graph bucket, with an upper bound on visible score blocks in any replay."""

    max_visible: int

    def __post_init__(self):
        if not 0 <= self.max_visible <= MAX_SCORES:
            raise ValueError("visible score bound must be in [0, 65536]")

    @property
    def run_strides(self):
        leaves = max(2, triton.cdiv(self.max_visible, TILE))
        return leaves, triton.cdiv(leaves, 2) if leaves > 2 else 0

    def scratch_shapes(self, rows):
        """Two ping-pong tensors of i64 keys, both reusable on the same stream."""
        return tuple((rows, stride, TOP_K) for stride in self.run_strides if stride)

    def launch(self, scores, score_stride, positions, output, scratch, rows):
        """Enqueue all stages on the current stream with preallocated scratch.

        Every nonnegative position must imply at most max_visible populated score blocks.
        Scores and packed output are contiguous within each row.
        """
        source_stride, other_stride = self.run_strides
        source = scratch[0]
        _tile_topk[(rows, source_stride)](
            scores, score_stride, positions, source, source_stride, TILE, TOP_K, RATIO,
            num_warps=LEAF_WARPS, num_stages=STAGES,
        )
        tiles = source_stride
        span = TILE
        if tiles > 2:
            other = scratch[1]
            while tiles > 2:
                tiles = triton.cdiv(tiles, 2)
                _join_runs[(rows, tiles)](
                    positions, source, source_stride, other, other_stride, span, TOP_K, RATIO,
                    num_warps=JOIN_WARPS, num_stages=STAGES,
                )
                source, other = other, source
                source_stride, other_stride = other_stride, source_stride
                span *= 2
        _pack_selection[(rows,)](positions, source, source_stride, output, span, TOP_K, RATIO,
                                 num_warps=JOIN_WARPS, num_stages=STAGES)
