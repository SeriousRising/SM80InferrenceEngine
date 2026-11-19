# Run native serving with the parallel QSA selector

From the repository root, use the pinned serving image to build an alternate QSA directory. This command runs on the CPU.

```sh
docker run --rm --network none --entrypoint /opt/v/bin/python \
	-v "$PWD:/repo" -w /repo -e TRITON_CACHE_DIR=/repo/.local/triton-qsa-parallel \
	qwen38-pp2:rebuilt tools/build_kernels.py --set qsa-parallel --out .local/qsa-parallel
```

Use the candidate `sm80-serve` binary with your existing serving flags and point `--qsa-kernels` at the new directory. Mount the directory if serving in a container. To roll back the selector, restore the original `--qsa-kernels` directory. Keep the original binary and image available for the serving rollback.

The VM131 comparison kept every deployed stock image byte-for-byte and added the three selector images. To make the same comparison with an existing eight-entry stock pack, run the following after the build. Set `base` to the stock directory used by your server, and pass the resulting `trial` directory to `--qsa-kernels`.

```bash
set -e
base=/path/to/current/kernels/qsa
built=.local/qsa-parallel
trial=$(mktemp -d .local/qsa-stock-plus-tree.XXXXXX)
cp -a "$base/." "$trial/"
for stage in qsa_select_tiles qsa_select_join qsa_select_pack
do
  cp "$built/$stage.cubin" "$built/$stage.ptx" "$trial/"
done
jq -S --slurpfile extension "$built/manifest.json" \
  '.kernels += [$extension[0].kernels[] | select(.name == "qsa_select_tiles" or .name == "qsa_select_join" or .name == "qsa_select_pack")]' \
  "$base/manifest.json" > "$trial/manifest.json"
sha256sum "$trial/manifest.json"
```

Set `SM80_QSA_PARALLEL_DIAGNOSTIC=1` to verify routing. For container serving, pass it through with `docker run -e SM80_QSA_PARALLEL_DIAGNOSTIC`. Each opt-in executor reports its workspace at load and logs its first parallel dispatch with row, visible-block, leaf and launch counts. For a paired timing run, use the same environment for every manifest and warm the server with a request of at least 8k tokens. With the opt-in pack, check the three `qsa-parallel:` dispatch records from the two target ranks and the MTP drafter before recording the timed workload. Keep the binary and QSA manifest hashes with the timings.

The tree runs on native decode and verify steps when the largest staged position has more than 512 complete blocks. In a mixed batch the pack kernel selects every causal token for shorter rows within budget. Prompt chunks and steps wholly within budget use `qsa_select`. Executors configured above 262,144 positions also use `qsa_select`. CUDA graphs key on the exact leaf bucket. The two-leaf bucket covers up to 4,096 blocks, so positions 16,386 and 16,387 use different buckets.

At 262,144 context and five slots, each executor reserves scratch for at most 25 decode rows. The two 64-bit buffers hold up to 32 and 16 runs of 512 keys per row and add 4,915,200 bytes (4.6875 MiB) per QSA executor. The two target ranks and drafter add 14,745,600 bytes (14.0625 MiB) combined if all three have that configuration. Each executor shares its two buffers across all its QSA layers on its own stream.

The loader includes this scratch in its device-memory check when it reads
a valid parallel pack. A caller measuring the stock footprint with zero
free memory can omit the QSA files. The diagnostic reports the required
memory for the supplied packages. With enough free memory to load the
model, a malformed QSA manifest or an incompatible selector constant fails
before the executor creates a CUDA stream or allocates device buffers.

## Measured serving throughput

VM131 ran the same release executable with the stock kernel pack, the
parallel selector, then the stock pack again in a fresh process. Each rate
below is the median of five cached 512-token greedy replies from one client.
It covers first nonempty streamed text through completion. The last two
columns are medians of the five changes for matching requests.

| Prompt length | Stock before, tokens/s | Parallel, tokens/s | Stock after, tokens/s | Gain vs. stock before | Gain vs. stock after |
|---|---:|---:|---:|---:|---:|
| 8k | 131.9 | 132.0 | 132.6 | +0.07% | −0.26% |
| 96k | 113.2 | 120.6 | 113.1 | +6.89% | +6.75% |
| 185k | 113.8 | 126.7 | 114.1 | +10.96% | +10.50% |

All five pairs at each deep context were faster against both stock runs.
The 24 cold-prompt and repeat requests and the 30 longer decode requests
matched all 18,432 generated IDs, cache counts and finish reasons. Both
pipeline ranks and the drafter logged a parallel dispatch during warmup.
The 8k and 96k cold time to first text changed by less than 0.6% in each
matched median. Each set of five shares one process and its hardware state.
[Hardware, workloads and measurements](https://github.com/SeriousRising/SM80InferrenceEngine/pull/39)

## Reproduce the measured kernel files

The comparison used the retained `qwen38-pp2:rebuilt` image
(`sha256:96e1aa3138da8d8b0e7826b0f8b675aff4a6bdfa1ba037ca97723975c2491af2`).
Triton and its assembler include build paths and source timestamps in each
cubin. The commands below use the recorded inputs from the container build.
A clean CPU rebuild reproduced all three cubins and their PTX byte for byte.

```bash
mkdir -p .local
work=$(mktemp -d "$PWD/.local/qsa-tree.XXXXXX")
mkdir "$work/parallel-native-src" "$work/built"
git archive 302d3a6dc738b58c99ae25b290e939fa6f8e9769 | tar -x -C "$work/parallel-native-src"
touch -m -d @1795035162 "$work/parallel-native-src/kernels/qsa/parallel_selector.py" \
  "$work/parallel-native-src/kernels/qsa/qsa.py"
docker run --rm --runtime=runc --network none --user "$(id -u):$(id -g)" \
  -e NVIDIA_VISIBLE_DEVICES=void -e HOME=/tmp -e TRITON_CACHE_DIR=/tmp/triton-tree \
  -v "$work:/work" -w /work --entrypoint /opt/v/bin/python qwen38-pp2:rebuilt \
  parallel-native-src/tools/build_kernels.py --set qsa-parallel --out /work/built
(
  cd "$work/built" || exit
  sha256sum -c <<'SHA'
cd060a4777f061a25aece3dabee8aaf929371939a6f414f976e3970e9c91a16a  qsa_select_tiles.cubin
2f9e06b0fa9fee9d549686c3cf45aacb1c23fe9b9b5902dece9b7c16271e5c54  qsa_select_join.cubin
9b7e04120270c199935fd099399051780ee6ba1443a0c272d245486ee054f06d  qsa_select_pack.cubin
SHA
)
```

Use `built="$work/built"` in the stock-pack assembly command above. The VM's
stock manifest had SHA-256
`a6fed8e3c6ca48db910ea87a0d0acdebe7735ccc903968c123780652d4739b73`.
The assembled parallel manifest had SHA-256
`408de6b5136b7b7abf182c6ebded02260bfec4b4c8699015a75e16e76af51b20`.
