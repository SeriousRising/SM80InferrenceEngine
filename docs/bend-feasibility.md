# Bend feasibility for an SM80 inference hobby project

Checked 2026-10-29. Recommendation: use **current Bend for a small, provable control-plane experiment**, and keep model execution in the existing CUDA/Python engine initially. A full efficient Qwen inference backend written solely in Bend would also require substantial compiler/runtime work. This experiment does not load a model, allocate GPU memory, or contact VM 131.

## Exact toolchain and evidence

The live [Bend site](https://bend-lang.com/) reports **2.0.39** and links to **bendlang/bend**. This is the current dependent-type/proof language; old HigherOrderCO Bend examples describe a different toolchain. The checked source is [tag v2.0.39, commit a3efe8a3801f423827424227172eed9802c5e6cb](https://github.com/bendlang/bend/tree/a3efe8a3801f423827424227172eed9802c5e6cb), dated 2026-10-23.

Local installation, downloads and generated artifacts are confined to this repository's ignored `.local/`. No shell configuration, system package, service, or GPU state was changed.

| Artifact | Provenance / SHA-256 |
|---|---|
| Installer inspected before executing | `https://bend-lang.com/install.sh`; `d573d4d66de6a9b7e126bfc6f7184b459e5e1906cae58f96f74a637504525af2` |
| Linux x64 Bend release archive | [Official v2.0.39 release](https://github.com/bendlang/bend/releases/tag/v2.0.39); installer verified `6cf462fd8f70b094a4950ebb709a9c4ffd8f1d1189d9cedf1fd63cd5d041c7ab` before extraction |
| Installed `.local/bend/bin/bend` | `2ec160fa4486d33aff51e9eedcc294d6b531dc10c279c00b0c00685dae2045cd` |
| Lean Linux archive | [Official Lean v4.34.0 release](https://github.com/leanprover/lean4/releases/tag/v4.34.0), `lean-4.34.0-linux.tar.zst`; verified `caaa98356098c85dc0fcbbd28e1ec66f39eb6551829972b752ff20e1286b646b` against GitHub release asset digest |
| Lean | `4.34.0`, commit `293d5d0c0c3f3dded4688b3ccd6a33939ac5102b` |
| Locally built BendTT kernel | `.local/bendtt`; `fc0db496e6aeb8baf771786db35b1b98c20d8e1c9b4746a04dbf80b073b497bf` |

The installer was downloaded with `curl -fsSL ... -o .local/bend-install.sh`, read in full, then run as `BEND_HOME="$PWD/.local/bend" BEND_NO_TELEMETRY=1 sh .local/bend-install.sh`. Its configured hash authenticated the archive relative to the HTTPS installer; this is not an independent signature. `bend version`, not `bend --version`, is the version command. The official guide was read with `bend guide`, including its `effects` supplement.

## What current Bend provides

The [pinned guide](https://github.com/bendlang/bend/blob/a3efe8a3801f423827424227172eed9802c5e6cb/guide/GUIDE.md) documents affine ownership, structural termination, dependent types, separate law/proof modules, binary fork/join calls, native C and JavaScript output. A pure `main` is normalized by the checker; this is not a performance benchmark. `!` requests GPU execution; absent GPU support it can fall back to the CPU. Parallel call syntax by itself therefore does not demonstrate GPU execution.

IO includes files, TCP/UDP, processes and channels. Foreign effects have C and JavaScript implementations. `Process.run` accepts an executable plus literal argument list, input and limits, making a Python worker bridge possible without a shell. That is a proposed integration, not a bridge tested here.

## SM80 and numerical backend assessment

The [native build driver](https://github.com/bendlang/bend/blob/a3efe8a3801f423827424227172eed9802c5e6cb/bend2/main.ts#L422) requires clang 14+ for CPU, 19+ for the GPU build, and CUDA headers/libraries on Linux. It links the CUDA driver and NVRTC; `nvcc` is not its compilation route.

The [CUDA implementation](https://github.com/bendlang/bend/blob/a3efe8a3801f423827424227172eed9802c5e6cb/bend2/comp.ts#L5115) selects visible device 0, requires concurrent managed-memory access, allocates with `cuMemAllocManaged`, and derives `--gpu-architecture=sm_<major><minor>` from that device. Thus an SM80 device requests `sm_80`; [NVIDIA's NVRTC 12.8 documentation](https://docs.nvidia.com/cuda/archive/12.8.1/nvrtc/index.html#supported-compile-options) lists that architecture. This is a source-based compatibility inference, **not a successful Bend GPU test on the CMP 170HX VM**. No multi-GPU distribution or NCCL path was found in the inspected compiler/runtime. Selecting the first visible device is not tensor parallelism across the two cards.

Current generated numerical code uses scalar `float` operations and sets NVRTC `--fmad=false`. The compiler contains no discovered matrix-multiply intrinsic, WMMA/MMA emission, cuBLAS or CUTLASS integration. A source search cannot prove that every compiler transformation is impossible; it does establish that there is no exposed tensor-core backend to build this project on today. The [Ampere tuning guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html#improved-tensor-core-operations) describes hardware tensor math support, which a suitable numerical implementation must explicitly exploit.

The [Base library](https://github.com/bendlang/bend/blob/a3efe8a3801f423827424227172eed9802c5e6cb/bend2/base.bend#L1670) exposes F32 operations, but no built-in F16, BF16, F64 or U64 numerical types were found in that release. U32 bit operations could express packed storage, but that would not provide a fast quantized GEMM automatically. Arrays are affine, their storage sizes are powers of two, and indexing wraps; a real tensor API would need shape/bounds rules of its own.

The project's [declared limitations](https://github.com/bendlang/bend/blob/a3efe8a3801f423827424227172eed9802c5e6cb/WONTFIX.txt) explicitly list F64/U64 as future work, F32 operations as axioms in the checker, no native-library export target yet, and no user-defined opaque handle type. The custom-effects guide also warns that runtime internals have no stable ABI. A C effect could be engineered to call an external CUDA library, but buffer ownership, linking, async completion and version compatibility remain work; that numerical implementation would sit outside the Bend proof.

## Runnable experiment and verification

[`experiments/bend/scheduler.bend`](../experiments/bend/scheduler.bend) computes admitted and queued request counts for a batch. The counts use Nat to make the propositions independent of U32 overflow. This is a deliberately small model: it has no request IDs, fairness, cancellation, token budgets, KV-cache allocations, or live engine connection. Its fork/join notation demonstrates the language form; parallelizing these tiny counts is not a performance recommendation.

[`LAWS.bend`](../experiments/bend/LAWS.bend) contains proposed experiment laws, rather than an approved inference-engine specification. [`PROOF.bend`](../experiments/bend/PROOF.bend) establishes for all capacities and pending counts:

- admitted + queued = pending;
- admitted <= capacity;
- four concrete examples, including zero capacity and an empty queue.

Run from the checkout on Linux x64 (requires `curl`, `sha256sum`, `tar`, `zstd`, and Node). The installer downloads the pinned official archives, verifies them before extraction, and builds the kernel entirely inside `.local/`:

```sh
bash experiments/bend/install.sh
bash experiments/bend/check.sh
```

Observed results:

```text
[(4n, 3n), (2n, 0n), (0n, 3n), (0n, 0n)]
[True{}, False{}, False{}, False{}]
ALL PROOFS CHECK
Use --verdict for mathematical validity.
ALL PROOFS CHECK
Use --verdict for mathematical validity.
Compiled Bend JS: 4225 admission cases and invalid Nat inputs passed.
Compiled Bend JS: 8609 bounded-admission cases passed.
ALL PROOFS CHECK
ALL PROOFS CHECK
Native Bend C: expected admission plans passed.
Native Bend C: expected bounded-admission decisions passed.
```

For each proof module, the final `ALL PROOFS CHECK` is from **`--verdict` with the independently built official BendTT kernel**, not just Bend's ordinary checker. The script verifies generated JavaScript against `min(capacity,pending)` for every pair from 0 through 64, rejects negative/fractional Nat inputs at the JS boundary, and checks both native executables' examples. Node was v24.19.0; bundled clang was 22.1.4. Its GCC include-directory warning was harmless. No throughput result is claimed.

### Bounded admission policy

[`policy.bend`](../experiments/bend/policy.bend) mirrors `ReferencePolicy::admit` using Nat capacities, usage, and token/cache reservations. [`BUDGET_PROOF.bend`](../experiments/bend/BUDGET_PROOF.bend) proves 13 laws: accepted and rejected transitions preserve request/token/cache bounds from valid usage, admission is monotone under componentwise-smaller usage, rejection changes nothing, and acceptance adds exactly the reservation.

The checked-in [`generate_cases.py`](../experiments/bend/generate_cases.py) produces 6,561 exhaustive small-input cases and 2,048 seeded random cases. Compiled JavaScript and `ReferencePolicy` agree on all 8,609. Cargo decodes the committed corpus for the Rust test. The standalone native C executable passes the policy's four boundary examples, and the selected runtime bridge below passes the full corpus.

These proofs cover the pure functions, not request-identity lifecycle rules, transport, generated-code behavior outside the tested cases, the Rust implementation generally, or CUDA execution.

### Request lifecycle policy

[`lifecycle.bend`](../experiments/bend/lifecycle.bend) models one submission as `Idle`, `Running{started}`, `Cancelling`, or `Released`, with generation-tagged inputs and delivery/release outputs. [`LIFECYCLE_PROOF.bend`](../experiments/bend/LIFECYCLE_PROOF.bend) proves nine laws: stale inputs and early cancellation acknowledgements change nothing; cancellation holds the reservation and suppresses delivery; acknowledgement and worker death release active submissions; and every release enters `Released`. Since `Released` is absorbing and silent, the last two properties imply at-most-once release over arbitrary event sequences.

The checked-in [`generate_lifecycle_cases.mjs`](../experiments/bend/generate_lifecycle_cases.mjs) uses compiled Bend JavaScript to generate all 69,905 sequences of lengths zero through four over eight inputs and matching/stale generations. The Rust differential checks the delivered event, release behavior, and reservation usage at every step; no observable divergence was found. Length four covers submit/cancel/acknowledge/duplicate and submit/worker-death/duplicate paths, but longer sequences are not exhaustively tested. The proofs do not certify generated code, transport, the Rust implementation generally, or multi-submission worker death. Rust cancellation and worker death have no generation parameter, so their stale-generation forms are model-side no-op filters rather than callable Rust API cases; submission/request-ID selection is also outside this per-submission model.

### Runtime bridge comparison

Two CPU mechanisms were prototyped on 2026-11-01. Both validated all 8,609 cases before timing, then measured 20,000 decisions after 1,000 warmups using `cargo run --release --bin bend-policy-bench -- 20000` on an AMD Ryzen 7 9800X3D. The Node comparison used Node v24.19.0; the selected C artifact also compiles with GCC 13.3.

| Mechanism | Median per decision | p99 per decision |
|---|---:|---:|
| In-process FFI to committed Bend-generated C | 0.020 µs | 0.030 µs |
| Long-lived Node process, one request/response line per decision | 5.180 µs | 7.900 µs |

For FFI, [`bridge.bend`](../experiments/bend/bridge.bend) returns the pure admission function through an IO wrapper so native compilation retains it. A small shim calls the generated decision directly, without allocating a Bend heap. The generated internal function is not a stable Bend ABI, so the exact C artifact and its shim are committed, regeneration is byte-checked by `check.sh`, and compiler upgrades require rerunning the differential tests. The process mechanism instead uses Bend's documented JavaScript exports and a strict eight-integer line protocol; it isolates crashes but adds transport, malformed-response, process-lifetime, and Node-deployment failure modes.

**Choice: in-process FFI.** Its median and p99 were about 259× and 263× lower respectively, it needs no runtime process or Node installation, and failure reporting is simpler; its cost is a `cc` build dependency and deliberate coupling to the pinned generated C rather than a supported stable native ABI. The Bend proofs still cover only the pure policy laws: they do not prove the shim, generated machine code, transport, range checks, or Rust integration. Inputs or reservation sums above the runtime's `2^48-1` immediate Nat limit are reported and rejected closed before generated code can fail-stop. The frontend uses `ReferencePolicy` by default and selects this bridge with `--policy bend`; the full corpus, failure accounting, and flag selection are Rust tests.

The Cargo build uses the committed C artifact, a C compiler, and `gzip` to decode both corpora into `OUT_DIR`. For proof verification, `check.sh` regenerates the C and JavaScript artifacts and both corpora into `.local/` and compares them with the committed artifacts and the decoded corpus bytes. The corpus generators write to stdout. Use `gzip -n -9` to reproduce the committed archives.

### Reproducing the independent kernel

The 580,367,391-byte Lean archive was downloaded from the official release, hashed, and extracted under `.local/lean-4.34.0-linux` (about 2.9 GiB extracted). The build commands were:

```sh
.local/lean-4.34.0-linux/bin/lean -c .local/bendtt.c .local/bend/bend2/bendtt.lean
.local/lean-4.34.0-linux/bin/leanc -O3 -DNDEBUG .local/bendtt.c -o .local/bendtt
BEND_NO_TELEMETRY=1 BENDTT="$PWD/.local/bendtt" \
  .local/bend/bin/bend experiments/bend/PROOF.bend --verdict
```

`BENDTT` avoids the default kernel cache outside this repo. The native CPU check emits C and explicitly adds Lean's bundled clang header directory; invoking that bundled clang directly through Bend's `CC` failed to find `stdbool.h`, so that path is not presented as working.

## What these proofs do and do not cover

The [BendTT checker/translator](https://github.com/bendlang/bend/blob/a3efe8a3801f423827424227172eed9802c5e6cb/bend2/safe.ts) and Lean kernel checked the pure count and bounded-admission models. They do not certify generated C/JS/CUDA, a tokenizer, model weights, numerical accuracy, a Python worker, foreign IO or hardware execution. The guide itself identifies the translation as unproved. Runtime Nat representation also has a finite limit even though the laws describe mathematical naturals.

Consequently, use the experiment as evidence that Bend can express and check a useful admission rule. If expanded later, independently test the implementation boundary and compare model outputs against the established backend. Do not interpret a passing law as a certificate for the whole inference service.

## Suggested next Bend slice

Keep the existing inference backend as the baseline. Next extend this pure model to request identity, then pass a bounded batch plan to a long-lived worker through a small versioned protocol. Implement one boundary at a time and measure it. Only consider replacing numerical kernels after a standalone SM80 GEMM experiment matches reference values and demonstrates useful tensor-core throughput. No numerical kernel or GPU integration was implemented or tested in this feasibility experiment.
