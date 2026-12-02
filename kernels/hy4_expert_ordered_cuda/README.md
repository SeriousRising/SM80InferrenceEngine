# Ordered Hy4 expert projection on SM80

`hy4_ordered_expert_n64_v1` takes the same eight arguments and immutable Marlin planes as W9's `hy4_fidelity_expert`. It launches 128 threads at grid `(24, pairs, 1)`. Gate and up take `top=16` and read the input at `pair/16`. Down takes `top=1` and reads the SwiGLU result at `pair`. Each projection uses its own block scale and lane 0 of its duplicated expert-global scale. The output remains indexed by the original token and top-16 slot.

The 64-column tile covers both halves of a Marlin N64 tile. For batched experts, eight neighboring threads read four consecutive words for the same K pair. The dot loop reuses four words and one decoded scale across the eight pairs in each K16 group. Sections K0–1023 and K1024–1535 sum independently in increasing K order, with the odd product first in every pair. The sections add before the BF16 cast. A logically singleton expert still uses 16 lanes per output and the W9 8/4/1/2 reduction. The candidate keeps the original route-per-tile geometry along grid Y, so routes that share an expert still decode that expert separately.

## Desktop gate

Run the commands below from the checkout root. Use the project's pinned CPU Python for fixture capture and host parity. The shipped W9 cubins and case pins live in `gate.py` and `cases.py`.

```sh
src=kernels/hy4_expert_ordered_cuda
run=.local/hy4-moe/ordered-sm80-v1
cpu=.local/hy4-reference/venv/bin/python
checkpoint=.local/hy4-reference/verified-local

"$cpu" -I "$src/gate.py" --build --nvcc /path/to/cuda-12.9/bin/nvcc
"$cpu" -I "$src/freeze.py" --checkpoint "$checkpoint" --out "$run"
"$cpu" -I "$src/gate.py" --prepare --checkpoint "$checkpoint" --fixtures "$run/fixtures"
fixture_pin=$(sha256sum "$run/fixtures/manifest.json" | cut -d' ' -f1)
"$cpu" -I "$src/gate.py" --host --fixtures "$run/fixtures" --fixtures-sha256 "$fixture_pin"
```

`freeze.py` regenerates the L1 operands for a real W17 C2 45-token prompt and the first 64 tokens of W16's sealed 67-token math prompt. It verifies every source shard used by the early layers before capture. Preparation checks the fixture SHA-256 pins, verifies the complete used expert shards and reads authenticated expert ranges into the Marlin layout. The host gate checks all gate, up, SwiGLU, down and weighted-reduce BF16 words. It includes the six W9 cases, W9 L31 M3, W14 L19 M36, both L1 cases, a reversed cached-query group and an M97 logical count spanning a 96-row prefix plus a one-row tail.

## CUDA gate

The private operator bundle includes the portable runner, the pinned W9 cubins, the candidate cubin and the authenticated case operands and repacked active expert matrices. It needs Python 3.11+ with NumPy and an SM80 CUDA driver. The jobs run serially on two approved idle SM80 cards. The default invocation prints a dry run. `--preflight` verifies all artifact digests and loads the Python runner without opening a CUDA context. Only `--execute` opens a device.

Both implementations run the W9 hit-count, SwiGLU and weighted-reduce kernels. The gate checks all five routed stages against the eager words and reports control-versus-candidate differences separately. It verifies guarded input and output boundaries, original expert indexing and saturation of logical hit counts. The first and last expert in each packed layer also pass through the released CUDA repack and scale permutation and compare byte-for-byte with the supplied matrices.

The timing jobs bracket the complete count, gate, up, SwiGLU, down and reduction sequence. They also bracket each full projection grid separately. Each pair changes implementation order, with the initial order reversed on the second card. A projection-only down interval uses the frozen activation. The timers exclude host loading, router, shared projections and final norm. CUDA parity and timing receipts require an operator run.

## Singleton Marlin experiment

`gate.py --singleton-pack32` selects `hy4_singleton_expert_pack32_v1` in the isolated gate.
It requires one logical row, 16 distinct routed experts, and the residual fixtures.
Build with `--build` or compare all eight BF16 stages on CPU with `--host`.
The default release directory is `.local/hy4-moe/singleton-pack32-sm80-v1`.

The kernel owns four Marlin word groups per CTA. A lane keeps four independent W9 partial sums across K. It consumes two K pairs for two output columns from each packed word. The final shuffle reduces each output in W9's order. The preflight and count checks constrain the experiment to singleton arithmetic.

With events enabled, the gate times the routed chain, each projection, reduction from frozen down output, and the routed chain through residual output. The full routed scopes check counts and all BF16 buffers that survive the in-place chain. The individual intervals check gate and up separately, and the parity pass checks the intermediate joined output. Host intervals capture event and kernel submission and end-event synchronization on the host's monotonic clock.
