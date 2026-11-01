# Retained vLLM source provenance

**Research date:** 2026-10-31  
**Scope:** read-only inspection of the stopped `cmp-pp2` container and its image. No container, service, model, or GPU workload was run.

## Verified source identity

The retained image is `qwen38-pp2:head`, image ID `sha256:a0188619bd0365b3237a542fb9af7cdde97156d64e0f0d0abd0f1eae2292cd89`. Its editable source tree is `/build/vllm`; the clean Python 3.12 environment is `/opt/v`. Package metadata identifies vLLM as `0.29.1rc1.dev402+ga5a30471f.ple1`.

The recorded base revision is **confirmed**, not corrected:

```text
a5a30471ff2bb7f0824f2da10e358af98d304472
```

The complete source reconstruction is the following ordered composition:

1. Upstream vLLM at the revision above.
2. Track B `qwen38-ple-ssd.patch`.
3. The 11-file PP2 overlay in `tuning-20260923/deploy/pp2-image/`, itself composed from the PP2/MTP, host-PLE, SM80 byte-copy, and Mamba-alignment patches.
4. Alex Brandes's `14457f89e5f7b14f2991ad6283aa9371976bdd5a` patch, adding an optional W4A16 MTP draft-only LM head.

All 11 September overlay files match their recorded SHA-256 values. The image's copy of the October patch is byte-identical to the local prior-work patch. Rebuilding from these stages reproduced all **3,115 non-generated recovered source files byte-for-byte**. There are no partial matches, unmatched edits, or unexplained source changes.

The recovered tree has 23 differences from upstream: 19 substantive source files, three `.orig` backups made by the final patch, and generated version metadata. Nearby October 18 thin-GEMM and warmup snapshots are absent from this image's history and are not part of the reconstruction.

### Change counts

Each source file has one primary theme. The n-gram embedding file is counted under SM80 byte-copy although it also contains PLE changes. No BF16 QSA indexer change was found; the retained behavior is the upstream base behavior.

| Theme | Files |
|---|---:|
| Host PLE, including SSD/graph support | 9 |
| PP2 | 3 |
| MTP, including the W4A16 draft head | 3 |
| Mamba block-table alignment | 2 |
| SM80 FP8 byte-copy | 1 |
| Other: INC/AutoRound quantization | 1 |
| BF16 QSA indexer | 0 |
| **Substantive source total** | **19** |
| Generated metadata and patch backups | 4 |

### Per-file inventory

Paths are relative to `vllm/`; counts are added/removed lines against the confirmed base. Every row is an exact match to the listed source or an exact composition of listed stages.

| File | +/− | Theme | Matching prior work |
|---|---:|---|---|
| `_version.py` | 24/0 | generated | Editable-install metadata |
| `compilation/breakable_cudagraph.py` | 5/2 | host PLE | Track B |
| `config/engram.py` | 3/1 | host PLE | PP2 host-PLE |
| `envs.py` | 19/1 | host PLE | PP2 host-PLE |
| `model_executor/layers/quantization/inc/config_parser.py` | 5/1 | other | Track B, INC/AutoRound |
| `model_executor/model_loader/default_loader.py` | 14/2 | host PLE | Track B |
| `model_executor/models/config.py` | 15/6 | PP2 | PP2/MTP |
| `models/deepseek_v41/nvidia/engram.py` | 21/17 | host PLE | PP2 host-PLE |
| `models/qwen4_exp/nvidia/model_state.py` | 37/9 | PP2 | Track B + PP2/MTP |
| `models/qwen4_exp/nvidia/mtp.py` | 173/36 | MTP | Track B + PP2/MTP + W4A16 draft head |
| `models/qwen4_exp/nvidia/mtp.py.orig` | 451/0 | generated | Pre-W4A16 PP2 backup |
| `models/qwen4_exp/nvidia/ngram_embedding.py` | 125/17 | SM80 FP8 byte-copy | Track B + PP2 host-PLE + byte-copy |
| `models/qwen4_exp/nvidia/ple_ssd.py` | 502/0 | host PLE | Track B |
| `models/qwen4_exp/nvidia/ple_ssd_io.c` | 113/0 | host PLE | Track B |
| `utils/hugepage_utils.py` | 303/0 | host PLE | PP2 host-PLE |
| `v1/core/kv_cache_utils.py` | 4/1 | PP2 | PP2/MTP |
| `v1/spec_decode/llm_base_proposer.py` | 20/5 | MTP | W4A16 draft head |
| `v1/spec_decode/llm_base_proposer.py.orig` | 1876/0 | generated | Pre-W4A16 upstream backup |
| `v1/worker/gpu/cudagraph_utils.py` | 25/5 | host PLE | Track B |
| `v1/worker/gpu/model_runner.py` | 9/0 | Mamba alignment | PP2 Mamba-alignment |
| `v1/worker/gpu/pp_utils.py` | 2/0 | Mamba alignment | PP2 Mamba-alignment |
| `v1/worker/gpu/spec_decode/eagle/utils.py` | 13/2 | MTP | W4A16 draft head |
| `v1/worker/gpu/spec_decode/eagle/utils.py.orig` | 155/0 | generated | Pre-W4A16 upstream backup |

Prior-work paths, all under `~/Projects/cmp170hx/`:

- Track B: `tuning-20260923/trackb/qwen38-ple-ssd.patch`.
- PP2/MTP: `tuning-20260923/pp2/qwen4exp-pp2-mtp.patch`.
- PP2 host-PLE: `tuning-20260923/pp2/hp-vllm-0.30.0-hugepages-ple-quant.rebased.patch`.
- SM80 byte-copy: `tuning-20260923/pp2/ple-fp8-bytecopy-sm80.patch`.
- PP2 Mamba alignment: `tuning-20260923/pp2/pp-mamba-align-blocktable-fix.patch`.
- W4A16 draft head: `alexbrandes-trial-20261019/applycheck/14457f89e.patch`.

## Verified build dependencies and binaries

Docker history and the retained Dockerfiles establish this build chain:

1. Ubuntu 24.04 and CUDA 13.0.1 form the lower base, followed by the custom `qwen-flash-sm80:0.1.7` image.
2. `tuning-20260923/trackb/Dockerfile` builds `qwen38-3bpw:a5a30471`. It creates the clean `/opt/v` environment, installs the pinned upstream vLLM wheel and constraints, then installs the patched source as an editable package using that wheel's precompiled extensions. It also compiles `ple_ssd_io.c` as `/opt/ple_ssd_io.so`.
3. `tuning-20260923/deploy/pp2-image/Dockerfile` adds the 11-file PP2 overlay.
4. Docker history shows the final image applying `14457f89e.patch` and running import checks.

Key versions in the active `/opt/v` environment are:

| Component | Version |
|---|---|
| Python | 3.12 |
| vLLM | 0.29.1rc1.dev402+ga5a30471f.ple1 |
| PyTorch | 2.13.0+cu130 |
| Triton | 3.7.1 |
| FlashInfer Python | 0.6.18.post1 |
| Transformers | 5.17.0 |
| NumPy | 2.3.5 |
| Humming Kernels | 0.1.12 |
| Hugging Face Hub | 1.32.0 |

The inherited base also contains a locally built `deep_ep 2.0.0+local` wheel, `flashinfer-jit-cache 0.6.17+cu130`, FlashInfer Python 0.6.17, and a kernel-requirements layer pinning TileLang 0.1.14 and Apache TVM FFI 0.1.12. These base-environment entries must not be confused with the clean venv's selected packages; its inventory has TileLang 0.1.12 and Apache TVM FFI 0.1.11.

All **18 vLLM shared objects** in the editable source layer are byte-identical to those in the pinned upstream wheel. The custom patches therefore change Python/C source and add the separately compiled PLE helper, but do not replace the upstream vLLM compiled kernels. Names and SHA-256 hashes are preserved in `.local/recovered/so-wheel-comparison.tsv` and `.local/recovered/custom-so-sha256.txt`.

Independent check (2026-10-31): `diff -rq` of the recovered image tree against the reconstruction, excluding `.so`, `__pycache__`, `.orig` and `_version.py`, differs only by an empty `vllm/third_party/triton_kernels/` directory in the image. The upstream wheel ships 40 files there; this retained build lacks them, which matters only if a Triton-kernels MoE path is selected.

## Rebuild

`build/Dockerfile` starts from `nvidia/cuda:13.0.1-runtime-ubuntu24.04@sha256:c3fde347d52d578c84fd644bc177bc7ec333feaf11550d990da4084d7612e4c7`, creates the same `/opt/v` Python 3.12 venv and `/build/vllm` editable layout, and sets the retained entrypoint, command, environment, labels, and `/opt/qwen-flash-sm80` working directory. `build/pylock.toml` pins all 203 non-vLLM distributions to hashed wheels. `build/build.sh` verifies the source archive, uv wheel, and upstream vLLM wheel SHA-256 values; the vLLM wheel is `ec0afb6db9f6035f9226fb7f497467db010ac3c59c3ec67250753575a0fe4855` and may be copied from `.local/recovered/upstream-vllm-wheel.whl` or fetched from the official vLLM wheel host.

Run from the repository root:

```bash
bash build/build.sh
bash build/verify.sh qwen38-pp2:rebuilt
```

Set `IMAGE_TAG` to change the output tag and `RECOVERED_WHEEL` to override the recovered-wheel path. Extra arguments to `build.sh` are passed to `docker build`. The Dockerfile applies `001-qwen38-ple-ssd.patch`, `002-pp2-overlay.patch`, and `003-w4a16-mtp-draft-head.patch` in that order, installs the pinned wheel, then performs the editable install and compiles `/opt/ple_ssd_io.so`. The expected download is approximately **6.0 GB**: 5.621 GB of pinned payloads (1.646 GB CUDA base, 3.600 GB Python wheels, 0.316 GB vLLM wheel, 0.043 GB source, and 0.017 GB uv), plus Ubuntu/CUDA apt packages and metadata.

`verify.sh` compares 3,119 recovered non-shared vLLM files, all 18 upstream shared objects, `/opt/ple_ssd_io.so`, and the 204-distribution venv inventory against checked-in retained-image hashes. It also reports missing or unexpected vLLM files. It does not compare the whole filesystem, prove numerical or runtime equivalence, or exercise model execution. Those require the quality gate and paired benchmark A/B against the retained image.

## Limits and license

This is source/build provenance and a statically validated rebuild recipe, not a completed image build or runtime validation. The patch composition was checked against the recovered tree, but Docker was not run; model correctness and performance were not tested. Raw recovery artifacts remain uncommitted under `.local/recovered/`, including `image-vs-upstream.diff`, `image-vs-upstream-numstat.tsv`, and `change-classification.tsv`.

vLLM is Apache-2.0 licensed. Recovered or redistributed derivative patches must retain the applicable Apache license, copyright, and notice obligations, including the SPDX notices already present in upstream-derived files. The redistributed patch stages include `build/patches/LICENSE` and `build/patches/NOTICE`.
