"""Run the candidate's host twin against frozen eager routed words."""
import ctypes as C
import json

import numpy as np

from cases import CANARY, E, GUARD, TOP, W, exact, load_layer


def padded(array):
    guard = GUARD // array.itemsize
    storage = np.full(array.nbytes + 2 * GUARD, CANARY, "u1").view(array.dtype)
    active = storage[guard:-guard].reshape(array.shape)
    active[:] = array
    return storage, active


def check_guards(storage, label):
    raw = storage.view("u1")
    fence = np.full(GUARD, CANARY, "u1")
    exact(raw[:GUARD], fence, label + " prefix")
    exact(raw[-GUARD:], fence, label + " suffix")


def chain(host, layer_ids, projections, a, *, logical=True, gate_only=False):
    import torch
    from torch.nn import functional as F
    from tools._cuda_test_common import bf16_bits_to_f32_np as f32, f32_to_bf16_bits_np as bf16

    ids = np.searchsorted(layer_ids, a["ids"]).astype("i4")
    exact(layer_ids[ids], a["ids"], "indexed experts")
    scheduled = np.concatenate((a.get("prefix_ids", np.empty((0, TOP), "i4")), a["ids"])) if logical else a["ids"]
    counts = np.minimum(np.bincount(scheduled.ravel(), minlength=E), 2)[layer_ids].astype("i4")
    buffers = {}
    for name, data in (("ids", ids), ("counts", counts), ("pre", a["pre"])):
        buffers[name] = padded(data)

    def project(name, x, top):
        storage, output = padded(np.full(a[name].shape, 0xA5A5, "u2"))
        code, scale, gain = projections[name]
        pointers = (x, code, scale, gain, buffers["ids"][1], buffers["counts"][1], output)
        host(*(C.c_void_p(p.ctypes.data) for p in pointers), top, ids.size)
        check_guards(storage, name)
        return output

    pre = buffers["pre"][1]
    gate = project("gate", pre, TOP)
    if gate_only:
        return gate
    up = project("up", pre, TOP)
    g = torch.from_numpy(gate).view(torch.bfloat16).clamp_max(10.)
    u = torch.from_numpy(up).view(torch.bfloat16).clamp(-10., 10.)
    act_storage, act = padded((F.silu(g) * u).view(torch.uint16).numpy())
    down = project("down", act, 1)
    check_guards(act_storage, "activation")
    for name, want in (("ids", ids), ("counts", counts), ("pre", a["pre"])):
        storage, active = buffers[name]
        check_guards(storage, name)
        exact(active, want, name + " unchanged")
    result = np.zeros_like(pre)
    for i in range(TOP):
        product = bf16(f32(down[:, i]) * a["weights"][:, i, None])
        result = bf16(f32(result) + f32(product))
    return dict(gate=gate, up=up, act=act, down=down, reduce=result)


def run_host(binary, root, specs, pack32=False):
    import torch

    torch.set_num_threads(3)
    lib = C.CDLL(str(binary.resolve()))
    host = lib.singleton_pack32_host if pack32 else lib.ordered_expert_host
    host.argtypes = [C.c_void_p] * 7 + [C.c_int, C.c_int]
    host.restype = None
    for layer in sorted({s["layer"] for s in specs}):
        ids, planes = load_layer(root, layer)
        residual = root / f"layer-{layer}" / "residual.npz"
        for spec in (s for s in specs if s["layer"] == layer):
            with np.load(root / spec["file"], allow_pickle=False) as a:
                actual = chain(host, ids, planes, a)
                if spec.get("residual"):
                    with np.load(residual, allow_pickle=False) as weights:
                        actual.update(residual_host(a, weights, actual["reduce"]))
                checks = {name: exact(value, a[name], f"{spec['name']} {name}") for name, value in actual.items()}
                if "prefix_ids" in a:
                    wrong = chain(host, ids, planes, a, logical=False, gate_only=True)
                    wrong_words = int(np.count_nonzero(wrong != a["gate"]))
                    if not wrong_words:
                        raise ValueError("the logical singleton negative control did not diverge")
                    checks["without_logical_prefix_changed_gate_words"] = wrong_words
            print(json.dumps(dict(spec, checks=checks, passed=True)), flush=True)


def residual_host(case, weights, reduced):
    import torch
    from kernels.hy4_moe_cuda.checkpoint_case import canonical_linear
    from tools._cuda_test_common import bf16_bits_to_f32_np as f32, f32_to_bf16_bits_np as bf16

    routed = canonical_linear(f32(reduced), f32(weights["routed_post"]))
    shared = canonical_linear(f32(case["shared_act"]), f32(weights["shared_down"]))
    joined = bf16(routed + shared)
    operand = torch.from_numpy(f32(joined))
    inv = torch.rsqrt(operand.square().mean(-1, keepdim=True) + 1e-5)
    block = bf16(f32(bf16((operand * inv).numpy())) * f32(weights["gain"]))
    residual = f32(case["ffn_residual"]).reshape(1, 4, -1)
    scaled = case["ffn_post"][:, :, None] * f32(block)[:, None, :]
    streams = bf16(scaled + residual).reshape(case["layer_streams"].shape)
    return dict(joined=joined, output=block, layer_streams=streams)
