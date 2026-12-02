# Hy4 text RoPE phase cache

The ordered Hy4 target can read FP32 rotary phases from a release-derived cache. PyTorch’s pinned CPU sine and cosine can differ from the W11 fidelity kernel near a BF16 rounding boundary. On the authenticated cold-32 prefill, changing only the rotary phases in the reference decoder reproduced W11’s 1,249 over-tolerance values at layer 35. The first changed query word was at row 24, head 37, channel 215. The phase cache is opt-in while physical qualification is pending.

## Generate and verify the cache

Use the pinned Linux PyTorch CPU environment and the release’s `config.json`. The tool checks the config, upstream Python sources, PyTorch commit and CPU library digest. It computes both attention families for every absolute position from 0 through 1,048,575 with the original Transformers rotary operator.

```bash
python -m tools.hy4_rope_cache --config "$CHECKPOINT/config.json" \
  --output "$PHASES" --chunk 8192 --threads 1 --generate
python -m tools.hy4_rope_cache --config "$CHECKPOINT/config.json" \
  --output "$PHASES" --chunk 16381 --threads 1 --verify-sha256 "$PHASES_SHA256"
```

Take `PHASES_SHA256` from a trusted generation receipt. Verification checks the detached digest and recalculates all 134,217,728 phase values. Generation publishes a new read-only file once the calculation matches the canonical v1 digest `3d2ce7e5a907dd7cf3f24404505daa18dcfa611095b9e0d196e39bc94f9b8152`. A CPU that produces different bytes fails this check.

The file has a 512-byte version and producer header. Its remaining 536,870,912 bytes store `[attention family, component, absolute position, pair]` as little-endian FP32. Indexed attention precedes sliding attention. Cosine precedes sine. The phases are derived solely from the release config and positions.

Generation with one worker took 3.98 seconds and reached 382,312 KiB of process RSS on the desktop. Verification with a different chunk size took 4.79 seconds and reached 408,892 KiB. These measurements cover the Python command and cache file, including its detached digest.

## Use the cache

Pass `--hy4-rope-cache "$PHASES" --hy4-rope-cache-sha256 "$PHASES_SHA256"` to the ordered `sm80-serve hy4` target. The same flags select the cache in the CPU `hy4-forward` diagnostic. The runtime checks the release config, header and entire artifact digest before using cached phases. The resident diagnostic gates use `HY4_RESIDENT_ROPE_CACHE` and `HY4_RESIDENT_ROPE_CACHE_SHA256`. The separate test-only intervention `HY4_RESIDENT_STAGE_REFERENCE_PHASES=1` overrides one isolated sliding attention call and cannot be combined with the production cache.

The resident allocation plan includes phase memory for the selected profile. Each rank stores 8 MiB for B, 128 MiB for A or 512 MiB for 1M. Startup reuses a pinned upload buffer of at most 1 MiB per rank. Contiguous queries read phases directly from the selected device bank. Indexed pooling uses strided device-to-device copies into existing scratch. Requests whose absolute positions exceed the profile’s uploaded range fail the target check.

Startup identity, the allocation plan and normal round traces carry `rope_phase_cache`. It is null when disabled. Otherwise it carries `sha256` and `version`. The allocation plan also reports `positions_per_rank` and `device_bytes_per_rank`. Dry runs verify the phase file before printing a successful plan. Completed request traces use the digest authenticated during target startup.

## W11 numerical controls

Layer 35 on the cold Q32 prompt differed first in the sliding attention query rotation. The native CPU run with the phase cache matched all 393,216 output stream words from the independently authenticated L35 inputs. With only RoPE phases substituted in the original native CPU executable, the complete Q32 run matched all 42 layers, the 32-row FP32 head, and the singleton FP32 head bit for bit.

Layer 19 on the arithmetic Q36 prompt reproduced its W11 signature when the existing MoE warp-tree RMSNorm ran on independently authenticated joined activations. It changed 18 normalized words and produced 15 stream errors over one BF16 ULP. The ordered RMSNorm reduction matched all 442,368 stream words in the host replay. The ordered resident MoE now uses the existing SM80 ordered RMSNorm kernel for this stage. The original native CPU executable matched all 42 Q36 layers, the 36-row FP32 head, and the singleton FP32 head bit for bit. Its full Q36 capture was byte-identical after changing only the phase source.

The true cached L36 singleton replay uses 32 independently reproduced SWA KV rows. Both phase sources matched all 16,384 gated attention words with the reference KV rows. Replacing only the L35 prefix phases with W11’s phases changed 350 L36 cache words and reproduced the first Q1 failure, including its 2,211 stream errors over one BF16 ULP. Both runs used the same authenticated singleton input.

W14 checked the frozen controls on SM80. At L19, the control first changed 18 `ffn.output` words within one BF16 ULP. Its final stream changed 32 words, with 15 more than one ULP and a maximum of nine. At L35, the control changed one `attn.rotated_q` word and then four `attn.gated` words exceeded one ULP. The layer output had 1,249 such errors, and 11 of 24 stages failed. The test-only pinned-phase intervention passed all 24 L35 stages. Both phase variants with the authentic seeded L36 cache passed all 25 stages. These measurements cover the legacy controls and the test-only intervention. W15 is queued to check the production phase cache and the ordered L19 norm on matched inputs.
