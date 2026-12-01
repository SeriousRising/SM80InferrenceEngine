"""Capture a routed layer's actual normalized input and eager outputs on CPU."""
import argparse
import json
from pathlib import Path
import sys


def canonical_linear(x, weight):
    """Independent host evaluation of the pinned BF16 dot order on recorded operands."""
    import numpy as np
    from tools._cuda_test_common import f32_to_bf16_rn_np as bf16

    rows, k = x.shape
    result = np.empty((rows, len(weight)), dtype=np.float32)
    for col in range(0, len(weight), 128):
        w = bf16(weight[col:col + 128])
        for row in range(rows):
            product = w * x[row]
            if rows == 1:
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--verify-checkpoint", action="store_true",
                        help="authenticate every shard and all subsequent range reads against the pinned release")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--layer", type=int, default=1, choices=range(1, 42))
    parser.add_argument("--tokens", type=int, nargs="+", default=[120000])
    parser.add_argument("--verify-dot-order", action="store_true", help="replay each eager dot using the proposed device reduction order")
    args = parser.parse_args()
    if not 1 <= len(args.tokens) <= 96:
        parser.error("the single-layer checkpoint capture accepts 1..96 text tokens")

    import torch
    # Import the pinned distribution before the repository's own `kernels` package.
    from transformers.models.hy_v4_flash import modeling_hy_v4_flash  # noqa: F401
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.hy4_reference_provenance import cpu_provenance
    from tools.hy4_reference_target import Target
    from tools.hy4_reference_weights import Checkpoint, TRANSFORMERS_SHA

    torch.set_num_threads(1)
    torch.set_default_device("cpu")
    weights = Checkpoint(args.checkpoint, verify=args.verify_checkpoint)
    if not weights.pinned_metadata:
        raise ValueError("expected the pinned Avifenesh checkpoint metadata")
    target = Target(weights, "bf16")
    case = dict(checkpoint=weights.metadata_revision, transformers=TRANSFORMERS_SHA, layer=args.layer,
                tokens=args.tokens, cpu=cpu_provenance("bf16", target.math_contract))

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
        if i == args.layer:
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
    with torch.inference_mode():
        target.run(target.begin(args.tokens), args.layer + 1)
    if args.verify_dot_order:
        verify_dot_order(case, weights)
    case["weight_provenance"] = weights.provenance
    case["weight_evidence"] = json.loads(weights.weight_evidence())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(case, allow_nan=False, separators=(",", ":")) + "\n")
    print(json.dumps(dict(layer=args.layer, tokens=args.tokens, distinct_experts=len(set(case["ids"])), case=str(args.out))))


if __name__ == "__main__":
    main()
