#!/usr/bin/env python3
"""gemv_bench.py: effective memory bandwidth of BF16 decode-shaped matmuls versus a device copy.

Runs inside the serving image on an idle GPU (needs torch). Each case is captured in a CUDA graph of
REPEAT calls so launch overhead is excluded; bandwidth counts weight bytes only.
"""
import json
import sys

import torch

REPEAT = 50
# (name, N, K) for BF16 layers the NVFP4 checkpoint leaves unquantized (Qwen3.8-Flash-Next shapes).
SHAPES = [
    ('gdn_in_proj_qkvz', 16384, 2560),
    ('gdn_out_proj', 2560, 6144),
    ('attn_qkv', 13312, 2560),
    ('attn_o', 2560, 6144),
    ('shared_gate_up', 1280, 2560),
    ('shared_down', 2560, 640),
    ('lm_head', 248320, 2560),
]


def graph_time(fn):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(REPEAT):
            fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(7):
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / REPEAT)
    return sorted(times)[3]  # median ms per call


def main():
    torch.cuda.set_device(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    out = {'device': torch.cuda.get_device_name(), 'cases': []}
    src = torch.empty(512 * 2**20, dtype=torch.uint8, device='cuda')
    dst = torch.empty_like(src)
    ms = graph_time(lambda: dst.copy_(src))
    out['copy_GBps'] = 2 * src.numel() / ms / 1e6  # read + write
    for name, n, k in SHAPES:
        w = torch.randn(n, k, dtype=torch.bfloat16, device='cuda')
        for m in (1, 5, 8):
            x = torch.randn(m, k, dtype=torch.bfloat16, device='cuda')
            ms = graph_time(lambda: torch.nn.functional.linear(x, w))
            out['cases'].append({'name': name, 'm': m, 'ms': round(ms, 4),
                                 'weight_GBps': round(w.numel() * 2 / ms / 1e6, 1)})
        del w
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
