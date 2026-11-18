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

Set `SM80_QSA_PARALLEL_DIAGNOSTIC=1` for a proof run. Pass it through with `docker run -e SM80_QSA_PARALLEL_DIAGNOSTIC` for container serving. Look for `qsa-parallel:` messages from both target ranks and the MTP drafter. Each executor reports its workspace at load and logs its first parallel dispatch with row, visible-block, leaf and launch counts. Unset the variable for timing. Keep the exact binary and QSA manifest hashes with the comparison.

The tree runs on native decode and verify steps when the largest staged position has more than 512 complete blocks. In a mixed batch the pack kernel selects every causal token for shorter rows within budget. Prompt chunks and steps wholly within budget use `qsa_select`. Executors configured above 262,144 positions also use `qsa_select`. CUDA graphs key on the exact leaf bucket. The two-leaf bucket covers up to 4,096 blocks, so positions 16,386 and 16,387 use different buckets.

At 262,144 context and five slots, each executor reserves scratch for at most 25 decode rows. The two 64-bit buffers hold up to 32 and 16 runs of 512 keys per row and add 4,915,200 bytes (4.6875 MiB) per QSA executor. The two target ranks and drafter add 14,745,600 bytes (14.0625 MiB) combined if all three have that configuration. Each executor shares its two buffers across all its QSA layers on its own stream.
