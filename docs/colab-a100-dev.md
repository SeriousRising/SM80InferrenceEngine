# Google Colab A100 (`sm_80`) Development & Verification Guide

Use Google Colab’s **`A100`** (`sm_80`) runtimes via the official `google-colab-cli` (`colab`) to compile SM80 kernels, run `--execute` numerical parity suites, and smoke-test single-GPU `Inkling-2-Mini` (`sm80-generate` / `sm80-serve --dp 1`) **without pausing production `:18420` on VM131**.

---

## 1. Scope: What Belongs on Colab vs VM131

### Why A100 (`sm_80`) Only — Not H100 (`sm_90`) or Blackwell (`sm_120`)
- All native kernel packs compile AOT **`-arch=sm_80` SASS cubins** (`tools/inkling_{moe,attn,ops}_cuda.py`, `tools/marlin_moe*.py`), which are not binary-compatible across major SM generations.
- The Rust runtime enforces `(major, minor) == (8, 0)` at load (`runtime/src/serve/inkling2_engine.rs:200`, `runtime/src/serve/engine.rs:1101`, `runtime/src/bin/layer0-run.rs:719`, `runtime/src/executor/manifest.rs:84`).
- A100 shares the exact GA100 per-SM limits (`164 KB` max smem/SM, `64K` regs/SM, `m16n8k16` MMA), so `0 B` spills/stack and numerical parity transfer 1:1 to VM131’s CMP 170HX.

### Use Colab A100 For
- Fast SM80 `nvcc` cubin builds and spill/stack checks (`marlin_moe`, `marlin_moe_fast`, `inkling_moe_cuda`, `inkling_attn_cuda`, `inkling_ops_cuda`).
- Isolated `--execute` SM80 CUDA kernel parity (`tools/test_inkling_{moe,attn,ops}_cuda.py`).
- Single-GPU `Inkling-2-Mini` end-to-end greedy/sampled parity, `sm80-generate` sweeps, `124K`/`256K` single-slot needle checks, single-GPU `sm80-serve --dp 1` HTTP/SSE/tool-call/thinking regression tests, and `nsys` timelines.
- New feature/kernel bring-up (e.g., future `I11` Vision ViT or new SM80 kernels) in parallel across multiple A100 VMs.

### Keep Strictly on VM131 (`2×` CMP 170HX)
Do **not** promote A100 timings directly to VM131 decisions:

| Dimension | Colab `A100-SXM4-40GB` | VM131 `CMP 170HX` (`2×`) | Impact |
|---|---|---|---|
| SMs | `108` | `74` (`0.69×`) | Changes wave quantization, Split-K, Marlin tiles, and `cuBLASLt` heuristics |
| HBM BW | `1,555 GB/s` | `1,577 GB/s` (`~1.01×`) | Close decode BW floor, but CMP 170HX has `+21%` more BW/SM → hits ALU/issue ceilings earlier |
| Power cap | `~400 W` | **`175 W`** (`82–85°C`) | Compute/TC-heavy wins on A100 can flatten under VM131’s 175 W cap (e.g., `P24v2`) |
| Topology | `1×` GPU (40 GiB) | `2×` 64 GiB, PCIe Gen1/2 x16 & x4 | Can’t validate `DP=2` scaling, `PP=2` Qwen3.8-Flash-Next, host PLE, or NVMe startup |

Always re-run final interleaved `ctl → cand → ctl` gates, `--cublaslt-tuning`, `DP=2` concurrency, and `baselines/` receipts on VM131.

---

## 2. Local Machine Setup (Already Configured)

- **CLI:** `google-colab-cli 0.8.0` installed via `uv tool install google-colab-cli` at `/home/charrison/.local/bin/colab`.
- **Auth:** OAuth2 (`--auth=oauth2`, default) authenticated and cached with an offline refresh token in the OS keyring.
  - Check auth/balance anytime:
    ```bash
    colab whoami
    colab usage
    colab sessions
    ```
  - **Do not run `colab auth` to fix CLI auth** — `colab auth` injects VM-side GCP credentials interactively. CLI re-auth is triggered by `colab --auth=oauth2 sessions` if the keyring token is ever revoked.
- **SSH:** `/home/charrison/.ssh/id_ed25519.pub` is present, so `colab ssh -s <session> -- <cmd>` works non-interactively (pass `</dev/null` when running from automated shells).
- **Agent skill:** Official `colab-operator` skill is installed at `~/.agents/skills/colab-operator/SKILL.md` and symlinked into local Claude, Codex, Gemini, OpenCode, and T3 Code Antigravity ACP skill directories.

---

## 3. Verified Environment & Cost (`2026-11-21`)

End-to-end validation run (`HEAD` `ea43d4c`, `.local/colab/results/inkling-dev-20261121-194015/`):
- **Provisioned GPU:** `NVIDIA A100-SXM4-40GB` (`compute_cap 8.0`, `40,960 MiB`)
- **CUDA:** `nvcc 13.0` + `/usr/local/cuda-13.0/targets/x86_64-linux/lib/libcublasLt.so.13.1.1.3` (same CUDA 13 generation as VM131)
- **Inkling-2-Mini VRAM fit on 40 GiB:**
  - Kernel parity (`< 2 GiB`), `sm80-generate` (`8k` / `131k` / `256k` 1-slot: `~25–34 GiB`), and `sm80-serve --dp 1` (`8k / 16-slot`: `26.5 GiB`) all fit comfortably.
  - `131k / 4-slot` (`38.0 GiB`) is tight on 40 GiB; use `1–2` slots at `131k` on 40 GiB.
- **Measured burn rate:** **`~5.0 compute units/hr`** (`1.14` units total for ~14 min including a full cold Rust + 61-kernel build, 19.6 GB HF pull, all 3 `--execute` parity suites, and `sm80-generate` `k=0`/`k=3` smoke).

---

## 4. Quick-Start Commands

All helper scripts live in gitignored `.local/colab/` and **default to dry-run** unless `--execute` is passed.

### One-Shot Build, Parity & Smoke (Auto-Stops VM on Exit)
```bash
# Dry-run preview (default)
bash .local/colab/run_inkling2_on_colab.sh

# Live run on current HEAD (streams local commit via git archive; no GitHub token needed)
bash .local/colab/run_inkling2_on_colab.sh --execute
```
What this does:
1. Provisions an A100 VM (`colab --config .local/colab/state/<session>.json new -s <session> --gpu A100`).
2. Streams `git archive <ref>` over `colab ssh` to `/content/SM80InferrenceEngine` (works for private repos and unpushed local branches).
3. Runs `.local/colab/inkling2_colab_bootstrap.sh --execute`:
   - Adds `/usr/local/cuda/bin` to `PATH` (minimal `colab ssh` shells omit it).
   - Installs Rust (`rustup`), builds all 5 Inkling SM80 kernel packs (`61` kernels) + release `sm80-generate`/`sm80-serve`.
   - Downloads `thinkingmachines/Inkling-2-Mini` (`~19.6 GB`) to fast local `/content/models/Inkling-2-Mini` SSD, exports `.ref.qep` packages and `32K` draft vocab.
   - Runs `tools/test_inkling_{moe,attn,ops}_cuda.py --execute` and `sm80-generate` (`k=0` vs `k=3 + IK1–IK4`) greedy parity.
4. Downloads JSON outputs + `colab_run.log` into `.local/colab/results/<session>-<timestamp>/`.
5. Guarantees `colab stop -s <session>` via an `EXIT` trap.

### Iterative Dev Session (`--keep`)
```bash
# Keep the A100 alive after initial bootstrap
bash .local/colab/run_inkling2_on_colab.sh --execute --ref my-feature-branch --session inkling-dev --keep

# Push an updated file or re-stream HEAD and run a targeted rebuild/parity test
CFG=.local/colab/state/inkling-dev.json
colab --config "$CFG" upload -s inkling-dev kernels/inkling_attn_cuda/inkling_rel_attn.cu \
  /content/SM80InferrenceEngine/kernels/inkling_attn_cuda/inkling_rel_attn.cu
colab --config "$CFG" ssh -s inkling-dev -- bash -lc '
  export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
  cd /content/SM80InferrenceEngine
  python3 tools/build_kernels.py --set inkling_attn_cuda --out build/kernels/inkling_attn_cuda
  python3 tools/test_inkling_attn_cuda.py --execute --kernels build/kernels/inkling_attn_cuda
' </dev/null

# ALWAYS stop when done
colab --config "$CFG" stop -s inkling-dev
```

---

## 5. Running Multiple Parallel Colab A100 Instances

Paid compute-unit accounts allow multiple concurrent Colab runtimes (subject to backend quota; exceeding the concurrent limit returns `TooManyAssignmentsError` without billing).

**Mandatory isolation rule for parallel agents/jobs:**
- Give every parallel run a **unique `--session <name>`** AND a **dedicated `--config <path>`** state file so concurrent CLI calls never race on `~/.config/colab-cli/sessions.json`.
- `.local/colab/run_inkling2_on_colab.sh` does this automatically (each `--session NAME` uses `.local/colab/state/NAME.json`):

```bash
# Example: two independent branches / experiments in parallel
bash .local/colab/run_inkling2_on_colab.sh --execute --session inkling-exp-a --ref branch-a &
bash .local/colab/run_inkling2_on_colab.sh --execute --session inkling-exp-b --ref branch-b &
wait
```

Or directly via `colab`:
```bash
colab --config .local/colab/state/job1.json new -s job1 --gpu A100
colab --config .local/colab/state/job2.json new -s job2 --gpu A100
# ...work independently...
colab --config .local/colab/state/job1.json stop -s job1
colab --config .local/colab/state/job2.json stop -s job2
```

Check all server-side assignments (across all config files) at any time:
```bash
colab sessions
colab usage
```

---

## 6. Gotchas & Hygiene Rules

1. **Always stop VMs when finished:** Idle VMs keep burning `~5.0` compute units/hr. Wrap scripts in `trap 'colab ... stop -s <name>' EXIT` and verify `Active assignments: 0` with `colab usage` at handoff.
2. **Minimal SSH `PATH`:** Non-login `colab ssh -- <cmd>` shells do **not** include `/usr/local/cuda/bin` or `$HOME/.cargo/bin`. Always export both explicitly in remote commands.
3. **Do not `pip install --upgrade` Colab’s core stack:** Colab already ships `numpy`, `transformers`, `safetensors`, and `huggingface_hub`; only install missing packages.
4. **Transient `503 Service Unavailable`:** Re-provisioning an A100 immediately (<30 s) after tearing one down can occasionally return a transient `503`. Wait ~15–30 s and retry.
5. **Interactive commands:** Never run bare `colab ssh`, `colab repl`, `colab auth`, or `colab drivemount` from an automated agent (they require a TTY). Use `colab ssh -s NAME -- CMD </dev/null` or `colab exec -s NAME -f script.py`.
6. **Weights vs Drive cache:** Keep the `19.6 GB` safetensors checkpoint on local `/content/` SSD (downloads in ~1–2 min on Google’s network). Only cache small artifacts (`build/kernels/`, release binaries, `fold-cache/`) on Drive if using interactive Drive mount.
7. **VM131 safety:** `.local/colab/inkling2_colab_bootstrap.sh` refuses to run on `vm131` / `cmp-dual-qwen`. Never run Colab scripts on VM131.
