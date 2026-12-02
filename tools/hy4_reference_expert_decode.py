"""Expand trained NVFP4 experts into the original eager BF16 matrix layout."""

import numba
import numpy as np
import torch

from .reference_layer0 import _E2M1, _FP8_E4M3


@numba.njit
def unpack(packed, scales, table):
    rows, columns = packed.shape
    out = np.empty((rows, 2 * columns), dtype=np.int16)
    for row in range(rows):
        for group in range(scales.shape[1]):
            scale = scales[row, group]
            for col in range(8 * group, 8 * (group + 1)):
                byte = packed[row, col]
                out[row, 2 * col] = table[scale, byte & 15]
                out[row, 2 * col + 1] = table[scale, byte >> 4]
    return out


def decode_bf16(packed, scales, gain):
    if (packed.ndim != 2 or scales.ndim != 2 or packed.shape[1] % 8
            or scales.shape != (packed.shape[0], packed.shape[1] // 8)):
        raise ValueError("invalid group-16 NVFP4 expert shape")
    # Match the eager FP32 multiplications in order, then use its Torch BF16 cast.
    fp32 = (_E2M1[None, :] * _FP8_E4M3[:, None]) * np.float32(gain)
    table = torch.from_numpy(fp32).to(torch.bfloat16).view(torch.int16).numpy()
    return torch.from_numpy(unpack(packed, scales, table)).view(torch.bfloat16)
