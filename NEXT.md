# Next step

Recommended serving config: `experiments/vllm/w8a16-mnbt8k.json` (see STATUS.md). The hillclimb window runs until 2026-11-02 22:00Z, then `rw-sm80-qwen-window2` stops sm80-* containers and keep-serving restores Maya.

1. **NVFP4 MoE decode kernel** — prototype `tools/nvfp4_moe_triton.py` (original modelopt layout, M <= 16). Integrate only if it beats `fused_marlin_moe` by >= 25 % per layer at M=5 including routing prep. Marlin stays for prefill; expert weights cannot be duplicated (~68 GB).
2. **Production switch** — Cody's call: a cmp-mode style entry for the recommended config needs the overlay file mounted and `SM80_W8A16=1`.
3. **Milestone 4/6** — the Rust frontend is merged; native execution remains research.
