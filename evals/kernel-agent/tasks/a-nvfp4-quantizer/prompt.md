# Unit: an NVFP4 quantizer for the exporter

## Context

The checkpoint stores the 512 routed experts of layers 0-47 in modelopt NVFP4, and
`tools/reference_layer0.py::dequantize_nvfp4` is our reference for that layout. The MTP drafter
layer (layer 48) stores its experts in BF16. To run the drafter on the same MoE kernels, the
exporter has to quantize those BF16 expert matrices to NVFP4 on the CPU, in exactly the layout the
kernels and the reference dequantizer read.

## What to build

In `tools/export_package.py`:

```python
def quantize_nvfp4(weights, group_size=16):
    """float32 matrix [rows, columns] -> (packed u8 [rows, columns // 2],
    block scales u8 [rows, columns // group_size], global scale as np.float32)"""
```

- The result is the inverse of `dequantize_nvfp4(packed, scales, float(global_scale), group_size)`
  in `tools/reference_layer0.py`. Read that function for the nibble order, the sign bit, the E2M1
  magnitudes and the E4M3 block-scale table. One global scale for the whole matrix.
- Block-scale bytes are positive finite E4M3 values. Byte 127 is NaN in E4M3FN and must never be
  written.
- Quantization error matters: these weights go straight into the drafter. Given your scales, each
  element takes the nearest representable value, and your scale choice must not waste the 4-bit
  range (a group whose largest value lands on a small code throws away resolution, and one whose
  values clip throws away the large weights).
- A matrix whose column count is not a whole number of scale groups and packed pairs is an error
  (`ExportError`). An all-zero matrix round-trips to zeros. The input is not modified.
- Existing functions in `tools/export_package.py` stay unchanged. Wiring the quantizer into the MTP
  package export is a later unit.

## Evidence that proves done

- Tests in `tests/test_export_package.py` that round-trip through the reference dequantizer and
  bound the error per scale group, including groups of very different magnitude in one matrix,
  negative values and zeros.
- `python3 -m unittest discover -s tests` passes.

NumPy only (as the exporter already uses it), no GPU.
