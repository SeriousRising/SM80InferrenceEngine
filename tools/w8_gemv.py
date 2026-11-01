#!/usr/bin/env python3
"""w8_gemv.py: Triton W8A16 skinny matmul (int8 weights, per-output-row scale, BF16 activations) for M <= 16.

Run inside the serving image on an idle GPU: prints correctness against a BF16 reference and timing against
cuBLAS BF16 at decode shapes. The kernel is also importable (w8a16_linear, quantize_rows) for an overlay.
"""
import json
import sys

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_N': bn, 'BLOCK_K': bk}, num_warps=w, num_stages=s)
        for bn in (16, 32, 64) for bk in (128, 256, 512) for w in (2, 4) for s in (2, 3, 4)
    ],
    key=['N', 'K', 'M_PAD'],
)
@triton.jit
def _w8a16_kernel(x_ptr, w_ptr, s_ptr, out_ptr, M, N, K, M_PAD: tl.constexpr,
                  BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, M_PAD)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((M_PAD, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0)
        w = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None],
                    mask=(offs_n[None, :] < N) & k_mask[:, None], other=0)
        acc += tl.dot(x, w.to(tl.bfloat16))
    scale = tl.load(s_ptr + offs_n, mask=offs_n < N, other=0.0)
    acc = acc * scale[None, :]
    ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(ptrs, acc.to(tl.bfloat16), mask=mask)


def quantize_rows(w):
    """BF16 [N, K] -> (int8 [N, K], fp32 scale [N]) with symmetric per-row scaling."""
    scale = w.float().abs().amax(dim=1).clamp(min=1e-8) / 127.0
    q = torch.round(w.float() / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return q.contiguous(), scale.contiguous()


def w8a16_linear(x, q, scale):
    m, k = x.shape
    n = q.shape[0]
    assert m <= 16 and x.dtype == torch.bfloat16 and x.is_contiguous()
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    grid = lambda meta: (triton.cdiv(n, meta['BLOCK_N']),)
    _w8a16_kernel[grid](x, q, scale, out, m, n, k, M_PAD=16)
    return out


def main():
    sys.path.insert(0, '/t')
    from gemv_bench import SHAPES, graph_time
    torch.cuda.set_device(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    torch.manual_seed(0)
    results = []
    for name, n, k in SHAPES:
        w = (torch.randn(n, k, device='cuda') * 0.02).to(torch.bfloat16)
        q, s = quantize_rows(w)
        dequant = (q.float() * s[:, None]).to(torch.bfloat16)
        for m in (1, 5, 8):
            x = torch.randn(m, k, device='cuda', dtype=torch.bfloat16)
            ref = torch.nn.functional.linear(x, dequant).float()
            got = w8a16_linear(x, q, s).float()
            rel = ((got - ref).norm() / ref.norm()).item()
            bf16_ms = graph_time(lambda: torch.nn.functional.linear(x, w))
            w8_ms = graph_time(lambda: w8a16_linear(x, q, s))
            results.append({'name': name, 'm': m, 'rel_err_vs_dequant': rel, 'bf16_ms': round(bf16_ms, 4),
                            'w8_ms': round(w8_ms, 4), 'speedup': round(bf16_ms / w8_ms, 2),
                            'w8_GBps': round(q.numel() / w8_ms / 1e6, 1)})
            print(json.dumps(results[-1]), flush=True)


if __name__ == '__main__':
    main()
