# Next step

The hillclimb window ended early on 2026-11-01 (hillclimb plateaued); Maya was handed back. See STATUS.md.

1. **Production switch (Cody's call):** a cmp-mode entry for `experiments/vllm/rec-v2.json` needs the W8A16 overlay mounted, `SM80_W8A16=1`, `TRITON_CACHE_DIR` inside a persistent cache mount, `--max-num-batched-tokens 8192` and `--gpu-memory-utilization 0.94`. Image: retained or `qwen38-pp2:rebuilt`.
2. **Power limit (Cody's call):** both cards hit the 175 W cap in prefill and multi-user decode; a measured A/B at a higher limit is the remaining hardware lever.
3. **Milestone 6 (research):** native Rust execution of one prepared Qwen step; the frontend and Bend admission bridge are in place.
