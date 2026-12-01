"""Capture a routed layer's actual normalized input and eager outputs on CPU."""
import argparse
import json
from pathlib import Path
import sys


def canonical_linear(x, weight, *, single=None):
    """Independent host evaluation of the pinned BF16 dot order on recorded operands."""
    import numpy as np
    from tools._cuda_test_common import f32_to_bf16_rn_np as bf16

    rows, k = x.shape
    if single is None:
        single = rows == 1
    result = np.empty((rows, len(weight)), dtype=np.float32)
    for col in range(0, len(weight), 128):
        w = bf16(weight[col:col + 128])
        for row in range(rows):
            product = w * x[row]
            if single:
                # Preserve each lane's increasing sequence of odd/even products, then
                # combine lane halves in the pinned GEMV's 8,4,1,2 shuffle order.
                pairs = product.reshape(len(w), -1, 16, 2)[:, :, :, ::-1]
                lanes = pairs.transpose(0, 2, 1, 3).reshape(len(w), 16, -1)
                lanes[:, :, 0] += np.float32(0)  # Each FP32 accumulator starts at positive zero.
                sums = np.add.accumulate(lanes, axis=2)[:, :, -1]
                sums = sums[:, :8] + sums[:, 8:]
                sums = sums[:, :4] + sums[:, 4:]
                total = (sums[:, 0] + sums[:, 1]) + (sums[:, 2] + sums[:, 3])
            else:
                total = np.zeros(len(w), dtype=np.float32)
                for first in range(0, k, 1024):
                    terms = product[:, first:first + 1024].reshape(len(w), -1, 2)[:, :, ::-1]
                    total += np.add.accumulate(terms.reshape(len(w), -1), axis=1)[:, -1]
            result[row, col:col + len(w)] = bf16(total)
    return result


def values(case, key):
    import numpy as np
    rows = len(case["tokens"])
    if key in ("weights", "logits", "ffn_post"):
        return np.asarray(case[key], dtype=np.float32).reshape(rows, -1)
    if key == "ids":
        return np.asarray(case[key], dtype=np.int32).reshape(rows, -1)
    return (np.asarray(case[key], dtype=np.uint32) << 16).view(np.float32).reshape(rows, -1)


def residual_outputs(case, checkpoint, reduced):
    import torch
    from tools._cuda_test_common import f32_to_bf16_rn_np as bf16

    prefix = f"model.layers.{case['layer']}.mlp."
    keep = len(reduced)
    rows = len(case["tokens"])
    post = canonical_linear(reduced, checkpoint.tensor(prefix + "routed_expert_up_proj.weight"), single=rows == 1)
    joined = bf16(post + values(case, "shared_down")[:keep])
    operand = torch.from_numpy(joined)
    inv = torch.rsqrt(operand.square().mean(-1, keepdim=True) + 1e-5)
    block = bf16(bf16((operand * inv).numpy()) * checkpoint.tensor(prefix + "combine_output_norm.weight"))
    out = dict(weighted_reduce=reduced, routed_post=post, joined=joined, output=block)
    if "ffn_post" in case:
        out["layer_streams"] = residual_streams(case, block)
    return out


def residual_streams(case, block):
    import numpy as np
    from tools._cuda_test_common import f32_to_bf16_rn_np as bf16

    rows, keep = len(case["tokens"]), len(block)
    if not np.array_equal(case["output"], case["ffn_norm"]):
        raise ValueError("unexpected post-MoE transform in a routed Hy4 layer")
    residual = values(case, "ffn_residual").reshape(rows, 4, -1)[:keep]
    streams = bf16(values(case, "ffn_post")[:keep, :, None] * block[:, None, :] + residual)
    return streams.reshape(keep, -1)


def verify_dot_order(case, checkpoint):
    import numpy as np

    rows = len(case["tokens"])
    prefix = f"model.layers.{case['layer']}.mlp."
    ids = np.asarray(case["ids"]).reshape(rows, 16)

    def read(name):
        return (np.asarray(case[name], dtype=np.uint32) << 16).view(np.float32).reshape(rows, -1)

    stats = {}

    def check(stage, actual, expected):
        diff, n = stats.get(stage, (0, 0))
        unequal = np.count_nonzero(actual.view(np.uint32) != expected.view(np.uint32))
        stats[stage] = diff + int(unequal), n + actual.size

    dense = [("pre", "input", "routed_expert_down_proj"), ("shared_gate", "input", "shared_experts.gate_proj"),
             ("shared_up", "input", "shared_experts.up_proj"), ("routed_post", "weighted_reduce", "routed_expert_up_proj"),
             ("shared_down", "shared_act", "shared_experts.down_proj")]
    for stage, src, name in dense:
        w = checkpoint.tensor(prefix + name + ".weight")
        check(stage, canonical_linear(read(src), w), read(stage))
    pre = read("pre")
    routed = {key: read("routed_" + key).reshape(rows, 16, -1) for key in ("gate", "up", "act", "down")}
    for e in np.unique(ids):
        tokens, slots = np.where(ids == e)
        for name in ("gate", "up", "down"):
            w = checkpoint.tensor(f"{prefix}experts.{name}_proj.weight", int(e))
            x = routed["act"][tokens, slots] if name == "down" else pre[tokens]
            check("routed_" + name, canonical_linear(x, w), routed[name][tokens, slots])
    for stage, (diff, count) in stats.items():
        print(json.dumps(dict(check="cpu_dot_order", stage=stage, layer=case["layer"], M=rows,
                              elements=count, different=diff)))
    if any(diff for diff, _ in stats.values()):
        raise ValueError("the CPU dot order differs from the captured eager backend")


def instrument(target, layer, case, *, residual=False):
    """Observe the pinned layer itself during a full-prefix or cached eager call."""
    import torch

    def bf(name, value):
        if value.dtype != torch.bfloat16:
            raise ValueError(f"unexpected eager arithmetic for {name}: {value.dtype}")
        case[name] = value.detach().reshape(-1).view(torch.uint16).tolist()

    def router(module, inputs, outputs):
        logits, weights, ids = outputs
        ordered, slots = ids.sort(dim=-1)
        case["ids"] = ordered.flatten().tolist()
        case["weights"] = weights.gather(-1, slots).flatten().tolist()
        case["logits"] = logits.flatten().tolist()

    def mlp(module, inputs, output):
        bf("input", inputs[0])
        bf("output", output)

    def observe_experts(module):
        # Observe the eager linear calls themselves, including SiLU's rounded input to down.
        # Eager visits experts in ascending ID; within each expert torch.where traverses
        # top-k positions first. Store each result at the resident router's sorted-ID slot.
        original_forward = module.forward

        def forward(x, ids, weights):
            ordered = ids.sort(dim=-1).values
            hits = ids.unique(sorted=True).tolist()
            width = x.shape[-1]
            fields = {key: x.new_empty((*ids.shape, width)) for key in
                      ("routed_gate", "routed_up", "routed_act", "routed_down")}
            operands = []
            for e in hits:
                _, tokens = torch.where(ids.T == e)
                slots = (ordered[tokens] == e).int().argmax(dim=-1)
                operands.append((tokens, slots))

            class Linears(torch.overrides.TorchFunctionMode):
                calls = 0

                def __torch_function__(self, func, types, args=(), kwargs=None):
                    value = func(*args, **(kwargs or {}))
                    if func is torch.nn.functional.linear:
                        tokens, slots = operands[self.calls // 2]
                        if self.calls % 2 == 0:
                            gate, up = value.chunk(2, dim=-1)
                            fields["routed_gate"][tokens, slots] = gate
                            fields["routed_up"][tokens, slots] = up
                        else:
                            fields["routed_act"][tokens, slots] = args[0]
                            fields["routed_down"][tokens, slots] = value
                        self.calls += 1
                    return value

            with Linears() as trace:
                result = original_forward(x, ids, weights)
            if trace.calls != 2 * len(hits):
                raise RuntimeError("eager expert linear trace disagrees with the selected experts")
            for name, value in fields.items():
                bf(name, value)
            bf("weighted_reduce", result)
            return result

        module.forward = forward

    original = target.layer

    def observe(i):
        decoder = original(i)
        if i == layer:
            if residual:
                def ffn_boundary(mod, args, result):
                    bf("ffn_residual", args[0])
                    case["ffn_post"] = result[0].detach().float().reshape(-1).tolist()
                decoder.ffn_hc.register_forward_hook(ffn_boundary)
                decoder.post_mlp_layernorm.register_forward_hook(lambda mod, a, y: bf("ffn_norm", y))
                decoder.register_forward_hook(lambda mod, a, y: bf("layer_streams", y))
            m = decoder.mlp
            m.register_forward_hook(mlp)
            m.gate.register_forward_hook(router)
            observe_experts(m.experts)
            for key, projection in (("pre", m.pre_expert_proj), ("shared_up", m.shared_experts.up_proj),
                                    ("shared_gate", m.shared_experts.gate_proj), ("routed_post", m.post_expert_proj),
                                    ("shared_down", m.shared_experts.down_proj)):
                projection.register_forward_hook(lambda mod, args, y, key=key: bf(key, y))
            m.shared_experts.down_proj.register_forward_pre_hook(lambda mod, args: bf("shared_act", args[0]))
            m.combine_output_norm.register_forward_pre_hook(lambda mod, args: bf("joined", args[0]))
        return decoder

    target.layer = observe


def verify_archive(path, expected_sha, state, layer, case):
    import hashlib
    import torch
    from safetensors import safe_open

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha:
        raise ValueError(f"production capture SHA-256 mismatch: {path}")
    prefix = f"layer.{layer}."
    with safe_open(path, framework="pt", device="cpu") as archive:
        meta = archive.metadata()
        if (meta.get("math_version") != "hy4-serving-v1" or meta.get("arithmetic") != "bf16"
                or meta.get("transformers_revision") != case["transformers"]
                or meta.get("checkpoint_metadata_revision") != case["checkpoint"]):
            raise ValueError("unexpected production capture contract")
        if "past_tokens" in case:
            calls = json.loads(meta.get("schedule_calls", "[]"))
            if (meta.get("schedule_schema") != "hy4-hf-schedule-v1" or len(calls) != 2
                    or calls[0]["query"] != case["past_tokens"] or calls[0]["retained_query_rows"] != len(case["past_tokens"])
                    or calls[1]["past"] != len(case["past_tokens"]) or calls[1]["query"] != case["tokens"]
                    or calls[1]["retained_query_rows"] != case["retained_query_rows"]):
                raise ValueError("production capture uses a different cached query or retained prefix")
        names = [f"layer.{layer-1}.streams", *(k for k in state.outputs if k.startswith(prefix))]
        if not torch.equal(state.tokens, archive.get_tensor("tokens")):
            raise ValueError("production capture token IDs differ")
        for key in names:
            actual, expected = state.outputs[key], archive.get_tensor(key)
            if (actual.dtype != expected.dtype or actual.shape != expected.shape or not torch.equal(
                    actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))):
                raise ValueError(f"eager tensor differs from the production capture: {key}")
    case["archive_sha256"] = digest
    case["archive_exact_stages"] = names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--verify-checkpoint", action="store_true",
                        help="authenticate every shard and all subsequent range reads against the pinned release")
    parser.add_argument("--archive", type=Path, help="compare full trained layer boundaries and attention traces with a frozen production capture")
    parser.add_argument("--archive-sha256", help="detached SHA-256 of the production capture")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--layer", type=int, default=1, choices=range(1, 42))
    parser.add_argument("--tokens", type=int, nargs="+", default=[120000])
    parser.add_argument("--past-tokens", type=int, nargs="+", help="warm and retain this independent HF cache before the query")
    parser.add_argument("--retain", type=int, help="number of query rows retained in the scheduled archive")
    parser.add_argument("--threads", type=int, default=1, help="pinned eager CPU intra-op thread count")
    parser.add_argument("--verify-dot-order", action="store_true", help="replay each eager dot using the proposed device reduction order")
    args = parser.parse_args()
    if bool(args.archive) != bool(args.archive_sha256):
        parser.error("--archive and --archive-sha256 must be supplied together")
    if not 1 <= len(args.tokens) <= 96:
        parser.error("the single-layer checkpoint capture accepts 1..96 text tokens")

    if args.retain is not None and (not args.past_tokens or not 1 <= args.retain <= len(args.tokens)):
        parser.error("--retain requires --past-tokens and a count within the query")
    if args.threads <= 0:
        parser.error("--threads must be positive")

    import torch
    # Import the pinned distribution before the repository's own `kernels` package.
    from transformers.models.hy_v4_flash import modeling_hy_v4_flash  # noqa: F401
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.hy4_reference_provenance import cpu_provenance
    from tools.hy4_reference_target import Target
    from tools.hy4_reference_weights import Checkpoint, TRANSFORMERS_SHA

    torch.set_num_threads(args.threads)
    torch.set_default_device("cpu")
    weights = Checkpoint(args.checkpoint, verify=args.verify_checkpoint)
    if not weights.pinned_metadata:
        raise ValueError("expected the pinned Avifenesh checkpoint metadata")
    target = Target(weights, "bf16")
    case = dict(checkpoint=weights.metadata_revision, transformers=TRANSFORMERS_SHA, layer=args.layer,
                tokens=args.tokens, cpu=cpu_provenance("bf16", target.math_contract))

    if args.past_tokens:
        from tools.hy4_reference_schedule import ScheduledTarget
        scheduled = ScheduledTarget(target)
        prior = scheduled.stage(None, args.past_tokens, "past").retain(len(args.past_tokens))
        keep = args.retain or len(args.tokens)
        case.update(past_tokens=args.past_tokens, retained_query_rows=keep)
        instrument(target, args.layer, case, residual=True)
        state = scheduled.stage(prior, args.tokens, "query").retain(keep).state
    else:
        instrument(target, args.layer, case, residual=args.archive is not None)
        with torch.inference_mode():
            state = target.run(target.begin(args.tokens), args.layer + 1, trace=args.archive is not None)
    if args.archive is not None:
        verify_archive(args.archive, args.archive_sha256, state, args.layer, case)
    if args.verify_dot_order:
        verify_dot_order(case, weights)
    case["weight_provenance"] = weights.provenance
    case["weight_evidence"] = json.loads(weights.weight_evidence())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(case, allow_nan=False, separators=(",", ":")) + "\n")
    print(json.dumps(dict(layer=args.layer, tokens=args.tokens, distinct_experts=len(set(case["ids"])), case=str(args.out))))


if __name__ == "__main__":
    main()
