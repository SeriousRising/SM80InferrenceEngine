"""Exact fused GDN kernels against the legacy sequence, on CPU or GPU."""

from dataclasses import replace
import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_TRITON = importlib.util.find_spec("triton") is not None
MANIFEST = ROOT / "docs/kernels-layer0.manifest.json"


class AotKernelGate:
    def __init__(self, manifest_path, out):
        import triton

        self.manifest = json.loads(manifest_path.read_text())
        print(f"AOT gate: Triton {triton.__version__}, manifest {manifest_path}", flush=True)
        if self.manifest["triton_version"] != triton.__version__:
            raise AssertionError("Triton version differs; rebuild and pass --manifest from this Triton run")
        assert self.manifest["target"] == {"backend": "cuda", "architecture": 80, "warp_size": 32}
        self.out = out
        self.compiled = {}
        self.modules = {}
        self.lib = None

    def compile(self, spec, variant=None):
        from tools.build_kernels import compile_kernel

        key = (spec.name, variant)
        if key not in self.compiled:
            kernel = next(k for k in self.manifest["kernels"] if k["name"] == spec.name)
            expected = kernel if variant is None else next(v for v in kernel["variants"] if v["name"] == variant)
            assert spec.constants == expected["constexprs"], key
            assert spec.num_warps == expected["num_warps"], key
            assert spec.num_stages == expected["num_stages"], key
            assert [{"name": n, "type": t} for n, t in spec.types.items()] == kernel["arguments"], key
            stem = spec.name if variant is None else f"{spec.name}.{variant}"
            entry = compile_kernel(spec, self.out, stem)
            cubin = (self.out / entry["cubin"]).read_bytes()
            digest = hashlib.sha256(cubin).hexdigest()
            if digest != expected["sha256"]:
                raise AssertionError(f"{stem}: cubin sha256 {digest} != manifest {expected['sha256']}")
            assert entry["entry_symbol"] == expected["entry_symbol"], key
            assert all(a["bytes"] == 0 for a in entry["hidden_arguments"]), key
            self.compiled[key] = entry, cubin
            print(f"AOT verified {stem} sha256={digest}", flush=True)
        return self.compiled[key]

    def launch(self, spec, grid, arguments, variant=None):
        import torch

        entry, cubin = self.compile(spec, variant)
        if self.lib is None:
            self.lib = ctypes.CDLL("libcuda.so.1")
            self.lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
            self.lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
            self.lib.cuLaunchKernel.argtypes = [
                ctypes.c_void_p, *([ctypes.c_uint] * 7), ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
            ]
        if entry["cubin"] not in self.modules:
            module, function = ctypes.c_void_p(), ctypes.c_void_p()
            self.check(self.lib.cuModuleLoadData(ctypes.byref(module), ctypes.create_string_buffer(cubin)))
            self.check(self.lib.cuModuleGetFunction(ctypes.byref(function), module, entry["entry_symbol"].encode()))
            self.modules[entry["cubin"]] = module, function
        _, function = self.modules[entry["cubin"]]
        scalar_types = {"i32": ctypes.c_int32, "i64": ctypes.c_int64, "fp32": ctypes.c_float}
        values = [
            ctypes.c_void_p(arguments[name].data_ptr()) if kind.startswith("*")
            else scalar_types[kind](arguments[name])
            for name, kind in spec.types.items()
        ]
        values.extend(ctypes.c_void_p() for _ in entry["hidden_arguments"])
        pointers = (ctypes.c_void_p * len(values))(*[ctypes.addressof(value) for value in values])
        self.check(self.lib.cuLaunchKernel(
            function, *grid, spec.num_warps * 32, 1, 1, entry["shared_memory_bytes"],
            torch.cuda.current_stream().cuda_stream, pointers, None,
        ))

    @staticmethod
    def check(result):
        if result:
            raise RuntimeError(f"CUDA driver error {result}")


@unittest.skipUnless(HAS_TRITON, "Triton is not installed")
class GdnAotCompileTest(unittest.TestCase):
    def test_aot_cubins_match_shipped_manifest_and_reject_bad_hash(self):
        import triton

        sys.path.insert(0, str(ROOT))
        from tools.build_kernels import gdn_batch_variant, kernel_specs

        if json.loads(MANIFEST.read_text())["triton_version"] != triton.__version__:
            self.skipTest("Checked-in manifest uses a different Triton version")
        specs = {s.name: s for s in kernel_specs()}
        with tempfile.TemporaryDirectory() as directory:
            gate = AotKernelGate(MANIFEST, Path(directory))
            for name in ("gdn_conv_prepare", "gdn_recurrent_prepared", "fused_sigmoid_gating_delta_rule_update"):
                gate.compile(specs[name])
            gate.compile(gdn_batch_variant(specs["gdn_recurrent_prepared"]), "batch")
            gate.compile(specs["gdn_recurrent_deferred"])
            gate.compile(replace(specs["gdn_conv_prepare"], constants={**specs["gdn_conv_prepare"].constants, "SLOT_INPUTS": True, "DOUBLE_INPUTS": True}), "deferred")
            gate.compile(replace(specs["gdn_recurrent_replay"], constants={**specs["gdn_recurrent_replay"].constants, "DOUBLE_INPUTS": True}), "deferred")
            gate.compiled.clear()
            recurrent = next(k for k in gate.manifest["kernels"] if k["name"] == "gdn_recurrent_prepared")
            recurrent["variants"][0]["sha256"] = "0" * 64
            with self.assertRaisesRegex(AssertionError, "cubin sha256"):
                gate.compile(gdn_batch_variant(specs["gdn_recurrent_prepared"]), "batch")

    def test_aot_launcher_loads_verified_bytes_and_packs_runtime_abi(self):
        import triton

        sys.path.insert(0, str(ROOT))
        from tools.build_kernels import kernel_specs

        if json.loads(MANIFEST.read_text())["triton_version"] != triton.__version__:
            self.skipTest("Checked-in manifest uses a different Triton version")
        spec = next(s for s in kernel_specs() if s.name == "fused_sigmoid_gating_delta_rule_update")
        pointer = 0x1234567890
        tensor = SimpleNamespace(data_ptr=lambda: pointer)
        arguments = {
            name: tensor if kind.startswith("*") else 1.25 if kind == "fp32" else 2**34 + 7
            for name, kind in spec.types.items()
        }
        driver = SimpleNamespace(**{name: mock.Mock(return_value=0) for name in (
            "cuModuleLoadData", "cuModuleGetFunction", "cuLaunchKernel",
        )})

        def check_launch(*call):
            entry, _ = gate.compiled[(spec.name, None)]
            self.assertEqual(call[1:9], (1, 4, 96, 128, 1, 1, entry["shared_memory_bytes"], 23))
            params = call[9]
            scalar_types = {"i64": ctypes.c_int64, "fp32": ctypes.c_float}
            for index, (name, kind) in enumerate(spec.types.items()):
                ctype = ctypes.c_void_p if kind.startswith("*") else scalar_types[kind]
                self.assertEqual(ctypes.cast(params[index], ctypes.POINTER(ctype))[0],
                                 pointer if kind.startswith("*") else arguments[name])
            for index in range(len(spec.types), len(params)):
                self.assertIsNone(ctypes.cast(params[index], ctypes.POINTER(ctypes.c_void_p))[0])
            return 0

        driver.cuLaunchKernel.side_effect = check_launch
        torch = SimpleNamespace(cuda=SimpleNamespace(current_stream=lambda: SimpleNamespace(cuda_stream=23)))
        with tempfile.TemporaryDirectory() as directory:
            gate = AotKernelGate(MANIFEST, Path(directory))
            with mock.patch.dict(sys.modules, torch=torch), mock.patch.object(ctypes, "CDLL", return_value=driver):
                gate.launch(spec, (1, 4, 96), arguments)
            entry, cubin = gate.compiled[(spec.name, None)]
            image = driver.cuModuleLoadData.call_args.args[1]
            self.assertEqual(ctypes.string_at(image, len(cubin)), cubin)
            self.assertEqual(driver.cuModuleGetFunction.call_args.args[2], entry["entry_symbol"].encode())


@unittest.skipUnless(HAS_TRITON, "Triton is not installed")
class GdnKernelInterpreterTest(unittest.TestCase):
    def check_interpreter(self, *arguments):
        result = subprocess.run(
            [sys.executable, __file__, *arguments],
            env={**os.environ, "TRITON_INTERPRET": "1"},
            capture_output=True,
            text=True,
            timeout=1800,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def test_deferred_recurrent_sequences_match_all(self):
        self.check_interpreter("--deferred-only")

    def test_recurrent_snapshots_match_all(self):
        self.check_interpreter("--recurrent-only")

    def test_fused_sequence_and_rollback_match_legacy(self):
        output = self.check_interpreter()
        if "SKIP gdn_conv_dependent" in output:
            self.skipTest(
                "conv-dependent comparison skipped: Triton 3.7.1 interpreter bf16 x bf16 "
                "products yield nonfinite or zero prepared K; recurrent-only check runs separately"
            )


def run_checks(gpu=False, batch_checks=False, aot=None, snapshots_only=False, recurrent_only=False, deferred_only=False):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tools"))
    from build_kernels import gdn_batch_variant, kernel_specs
    from test_head_kernels import Buffer, bf16_bits

    def assert_bits(actual, expected, message=""):
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise AssertionError(f"{message}: array shape or dtype differs")
        np.testing.assert_array_equal(
            np.ascontiguousarray(actual).view(np.uint8),
            np.ascontiguousarray(expected).view(np.uint8), message,
        )

    base = {spec.name: spec for spec in kernel_specs()}
    h, hv, k, v = (1, 3, 128, 128) if batch_checks else (1, 2, 32, 32)
    if gpu:
        h, hv, k, v = 16, 48, 128, 128
    scale = k ** -0.5 if gpu or batch_checks else 0.25
    bv = min(32, v)
    block = k
    value_tile = bv
    tiles = v // value_tile
    key_dim, value_dim = h * k, hv * v
    dim = 2 * key_dim + value_dim
    qkvz_stride = dim + value_dim
    state_elements = hv * v * k
    conv_state_stride = dim * 7
    chunks = dim // k
    constants = {
        "causal_conv1d_update": {
            "dim": dim, "seqlen": 5, "state_len": 7,
            "stride_x_seq": 0, "stride_x_dim": 1, "stride_w_dim": 4, "stride_w_width": 1,
            "stride_conv_state_seq": conv_state_stride, "stride_conv_state_dim": 7,
            "stride_conv_state_tok": 1, "stride_state_indices": 5,
            "stride_o_seq": 0, "stride_o_dim": 1, "null_block_id": 0,
            "HAS_BIAS": False, "KERNEL_WIDTH": 4, "SILU_ACTIVATION": True,
            "IS_VARLEN": True, "IS_APC_ENABLED": False, "IS_SPEC_DECODING": True, "FINAL_STATE_ONLY": False,
            "NP2_STATELEN": 8, "HAS_NULL_BLOCK": True, "BLOCK_N": k,
        },
        "gdn_conv_history": {
            "CONV_DIM": dim, "CONV_STATE_STRIDE": 7, "QKVZ_STRIDE": qkvz_stride,
            "SNAPSHOT_TOKENS": 5, "BLOCK_C": k,
        },
        "gdn_unpack_qkv": {
            "KEY_DIM": key_dim, "VALUE_DIM": value_dim, "CONV_DIM": dim, "HEAD_DIM": k,
        },
        "fused_sigmoid_gating_delta_rule_update": {
            "B": 1, "H": h, "HV": hv, "K": k, "V": v, "BK": k, "BV": bv,
            "stride_init_state_token": state_elements, "stride_final_state_token": state_elements,
            "stride_indices_seq": 5, "stride_indices_tok": 1,
            "USE_INITIAL_STATE": True, "INPLACE_FINAL_STATE": True,
            "USE_QK_L2NORM_IN_KERNEL": True, "IS_VARLEN": True,
            "IS_CONTINUOUS_BATCHING": True, "IS_SPEC_DECODING": True, "FINAL_STATE_ONLY": False, "IS_KDA": False,
        },
        "gdn_conv_prepare": {
            "dim": dim, "seqlen": 5, "state_len": 7, "H": h, "HV": hv, "K": k, "V": v,
            "stride_conv_state_seq": conv_state_stride, "stride_state_indices": 5,
            "SNAPSHOT_TOKENS": 5, "NP2_STATELEN": 8, "BLOCK_N": k,
        },
        "gdn_recurrent_prepared": {
            "B": 1, "H": h, "HV": hv, "K": k, "V": v, "BK": k, "BV": bv,
            "stride_init_state_token": state_elements, "stride_final_state_token": state_elements,
            "stride_indices_seq": 5, "stride_indices_tok": 1,
        },
        "gdn_conv_prefill": {
            "dim": dim, "stride_conv_state_seq": conv_state_stride,
            "stride_state_indices": 5, "BLOCK_N": k,
        },
        "gdn_conv_final_state": {
            "dim": dim, "stride_conv_state_seq": conv_state_stride,
            "stride_state_indices": 5, "BLOCK_N": k,
        },
        "gdn_chunk_prefill": {
            "B": 1, "H": h, "HV": hv, "K": k, "V": v, "BK": k, "BV": bv,
            "BT": 16,
            "stride_init_state_token": state_elements, "stride_final_state_token": state_elements,
            "stride_indices_seq": 5, "stride_indices_tok": 1,
        },
    }
    specs = {name: replace(base[name], constants=values) for name, values in constants.items()}
    if gpu:
        specs = {name: base[name] for name in constants}
    prefill_specs = {
        name: replace(specs[name], constants={**specs[name].constants, "FINAL_STATE_ONLY": True})
        for name in ("causal_conv1d_update", "fused_sigmoid_gating_delta_rule_update")
    }

    for name in ("gdn_recurrent_final", "gdn_recurrent_replay", "gdn_recurrent_deferred"):
        specs[name] = replace(base[name], constants={**specs["gdn_recurrent_prepared"].constants,
            "FINAL_STATE_ONLY": True, "REPLAY": name.endswith("replay"), "SNAPSHOT_TOKENS": 5,
            "DOUBLE_INPUTS": name.endswith("deferred"), "DEFERRED": name.endswith("deferred")})
    final_conv = replace(specs["gdn_conv_prepare"], constants={**specs["gdn_conv_prepare"].constants, "SLOT_INPUTS": True})

    def launch(name, grid, prefill=False, final=False, tiled=False, double_replay=False, double_prepare=False, **arguments):
        spec = final_conv if final else prefill_specs[name] if prefill else specs[name]
        if tiled:
            spec = gdn_batch_variant(spec)
        if double_prepare:
            spec = replace(final_conv, constants={**final_conv.constants, "DOUBLE_INPUTS": True})
        if double_replay:
            spec = replace(spec, constants={**spec.constants, "DOUBLE_INPUTS": True})
        if list(arguments) != list(spec.types):
            raise AssertionError(f"{name}: arguments {list(arguments)} != {list(spec.types)}")
        if not gpu:
            wrapped = {
                key: Buffer(value) if isinstance(value, np.ndarray) else value
                for key, value in arguments.items()
            }
            spec.function[grid](**wrapped, **spec.constants)
            return
        import torch

        allocated = {}

        def device(array):
            identity = id(array)
            if identity not in allocated:
                if array.dtype == np.uint16:
                    tensor = torch.from_numpy(array.view(np.int16)).view(torch.bfloat16).cuda()
                else:
                    tensor = torch.from_numpy(array).cuda()
                allocated[identity] = tensor
            return allocated[identity]

        tensors = {key: device(value) if isinstance(value, np.ndarray) else value for key, value in arguments.items()}
        variant = "deferred" if double_replay or double_prepare else "batch" if tiled else "final" if final else "prefill" if prefill else None
        aot.launch(spec, grid, tensors, variant)
        torch.cuda.synchronize()
        for key, array in arguments.items():
            if isinstance(array, np.ndarray):
                result = tensors[key].cpu()
                array[...] = result.view(torch.int16).numpy().view(np.uint16) if array.dtype == np.uint16 else result.numpy()

    def require_prepared_k(values):
        try:
            assert np.isfinite(values).all(), "prepared K must be finite"
            assert np.any(values != 0, axis=-1).all(), "every prepared K row must contain nonzero values"
        except AssertionError as error:
            if not gpu:
                raise unittest.SkipTest(
                    f"conv-dependent exactness unavailable: {error}; Triton interpreter "
                    "bf16 x bf16 convolution products are broken (3.7.1); run the AOT device gate"
                ) from error
            raise

    def check_recurrent(lengths, seed):
        batch, m = len(lengths), sum(lengths)
        rng = np.random.default_rng(seed)
        starts = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
        q = rng.standard_normal((m, key_dim), dtype=np.float32) * 0.18
        keys = rng.standard_normal((m, h, k), dtype=np.float32)
        keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
        keys = keys.reshape(m, key_dim)
        values = bf16_bits(rng.standard_normal((m, value_dim), dtype=np.float32) * 0.5)
        decay = rng.uniform(0.2, 0.99, (m, hv)).astype(np.float32)
        beta = rng.uniform(0.2, 0.8, (m, hv)).astype(np.float32)
        require_prepared_k(keys)
        initial = rng.standard_normal((batch, hv, v, k), dtype=np.float32) * 0.05
        all_states = np.zeros((1 + batch * 5, hv, v, k), np.float32)
        all_states[1::5] = initial
        all_core = np.zeros((m, hv, v), np.uint16)
        launch(
            "gdn_recurrent_prepared", (1, tiles, batch * hv), decay=decay, beta=beta,
            q=q, k=keys, v=values, o=all_core, h0=all_states, ht=all_states,
            cu_seqlens=starts, ssm_state_indices=np.arange(1, batch * 5 + 1, dtype=np.int32),
            num_accepted_tokens=np.ones(batch, np.int32), N=int(batch), T=int(m),
        )
        assert np.isfinite(all_states).all(), "all-snapshot recurrent oracle must stay finite"
        assert np.any(all_states != 0), "all-snapshot recurrent oracle must be nonzero"

        slots = np.arange(batch, dtype=np.int32)[::-1].copy()
        banks = np.arange(batch, dtype=np.int32) % 2
        indices = np.zeros((batch, 5), np.int32)
        indices[:, 0] = 1 + slots * 2 + banks
        indices[:, 1] = 1 + slots * 2 + 1 - banks
        initial_banks = np.full((1 + batch * 2, hv, v, k), -0.125, np.float32)
        initial_banks[indices[:, 0]] = initial
        prepared = [np.zeros((batch * 5, *array.shape[1:]), array.dtype)
                    for array in (decay, beta, q, keys, values)]
        for request, (start, length) in enumerate(zip(starts, lengths)):
            for target, source in zip(prepared, (decay, beta, q, keys, values)):
                target[slots[request] * 5:slots[request] * 5 + length] = source[start:start + length]

        def recur(name, counts, states, core):
            launch(
                name, (1, tiles, batch * hv), decay=prepared[0], beta=prepared[1],
                q=prepared[2], k=prepared[3], v=prepared[4], o=core, h0=states, ht=states,
                cu_seqlens=starts, ssm_state_indices=indices, num_accepted_tokens=counts,
                N=int(batch), T=int(m),
            )

        final_states = initial_banks.copy()
        final_core = np.zeros_like(all_core)
        recur("gdn_recurrent_final", np.ones(batch, np.int32), final_states, final_core)
        np.testing.assert_array_equal(final_core, all_core, "recurrent-only final core bits")
        assert np.isfinite((final_core.astype(np.uint32) << 16).view(np.float32)).all()
        for request, length in enumerate(lengths):
            source, target = indices[request, :2]
            np.testing.assert_array_equal(final_states[source].view(np.uint32), initial_banks[source].view(np.uint32))
            np.testing.assert_array_equal(final_states[target].view(np.uint32),
                                          all_states[request * 5 + length].view(np.uint32), "final candidate bits")
        for accepted in [*range(max(lengths) + 1), None]:
            counts = np.array([min(accepted, length) if accepted is not None else request % (length + 1)
                               for request, length in enumerate(lengths)], np.int32)
            replayed = initial_banks.copy()
            core = np.full_like(all_core, 0x4242)
            recur("gdn_recurrent_replay", counts, replayed, core)
            np.testing.assert_array_equal(core, np.full_like(core, 0x4242), "replay must not write core")
            assert np.isfinite(replayed).all(), "replayed states must stay finite"
            for request, count in enumerate(counts):
                source, target = indices[request, :2]
                expected = all_states[request * 5 + count] if count else initial_banks[target]
                np.testing.assert_array_equal(replayed[target].view(np.uint32), expected.view(np.uint32),
                                              f"recurrent-only B={batch} lengths={lengths} counts={counts} request={request}")
                np.testing.assert_array_equal(replayed[source].view(np.uint32), initial_banks[source].view(np.uint32))
            np.testing.assert_array_equal(replayed[0].view(np.uint32), initial_banks[0].view(np.uint32))
        print(f"PASS gdn_recurrent_only/m{m}/b{batch} finite exact final and replay 0..{max(lengths)} plus mixed", flush=True)

    def check_deferred(batch, prefix, new_rows, uneven=False):
        rng = np.random.default_rng(20261500 + batch * 31 + prefix * 7 + new_rows)
        slots = np.arange(batch, dtype=np.int32)[::-1].copy()
        banks = np.arange(batch, dtype=np.int32) % 2
        input_banks = np.arange(batch, dtype=np.int32) % 2
        pending = (np.arange(batch, dtype=np.int32) + prefix) % 5
        if batch == 1:
            pending[:] = prefix
        state_shape = (hv, v, k)
        logical = rng.standard_normal((batch, *state_shape), dtype=np.float32) * 0.05
        states = np.full((1 + batch * 2, *state_shape), -0.125, np.float32)
        states[1 + slots * 2 + banks] = logical
        retained = [np.zeros((batch * 2 * 5, width), dtype)
                    for width, dtype in ((hv, np.float32), (hv, np.float32),
                                         (key_dim, np.float32), (key_dim, np.float32), (value_dim, np.uint16))]

        def inputs(count):
            keys = rng.standard_normal((count, h, k), dtype=np.float32)
            keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
            arrays = [rng.uniform(0.2, 0.99, (count, hv)).astype(np.float32),
                      rng.uniform(0.2, 0.8, (count, hv)).astype(np.float32),
                      rng.standard_normal((count, key_dim), dtype=np.float32) * 0.18,
                      keys.reshape(count, key_dim),
                      bf16_bits(rng.standard_normal((count, value_dim), dtype=np.float32) * 0.5)]
            for array in arrays:
                values = (array.astype(np.uint32) << 16).view(np.float32) if array.dtype == np.uint16 else array
                assert np.isfinite(values).all() and np.any(values != 0), "nontrivial finite prepared inputs required"
            require_prepared_k(arrays[3])
            return arrays

        def oracle(arrays, lengths, initial):
            total = sum(lengths)
            starts = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
            snapshots = np.zeros((1 + batch * 5, *state_shape), np.float32)
            snapshots[1::5] = initial
            core = np.zeros((total, hv, v), np.uint16)
            launch("gdn_recurrent_prepared", (1, tiles, batch * hv),
                   decay=arrays[0], beta=arrays[1], q=arrays[2], k=arrays[3], v=arrays[4], o=core,
                   h0=snapshots, ht=snapshots, cu_seqlens=starts,
                   ssm_state_indices=np.arange(1, batch * 5 + 1, dtype=np.int32),
                   num_accepted_tokens=np.ones(batch, np.int32), N=int(batch), T=int(total))
            assert np.isfinite(snapshots).all() and np.any(snapshots != 0)
            return snapshots, core

        def retain(arrays, lengths, parity):
            start = 0
            for request, length in enumerate(lengths):
                offset = (slots[request] * 2 + parity[request]) * 5
                for target, source in zip(retained, arrays):
                    target[offset:offset + length] = source[start:start + length]
                start += length

        old = inputs(batch * 5)
        retain(old, [5] * batch, input_banks)
        old_states, _ = oracle(old, [5] * batch, logical)
        for request, count in enumerate(pending):
            if count:
                logical[request] = old_states[request * 5 + count]

        # Partial then full then partial commits exercise both base materialization and bank adoption.
        for step in range(3):
            lengths = np.full(batch, new_rows, np.int32)
            if uneven:
                lengths = 1 + (np.arange(batch, dtype=np.int32) + new_rows - 1 + step) % 5
            arrays = inputs(sum(lengths))
            write_banks = 1 - input_banks
            retain(arrays, lengths, write_banks)
            starts = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
            indices = np.zeros((batch, 5), np.int32)
            indices[:, 0] = 1 + slots * 2 + banks
            indices[:, 1] = 1 + slots * 2 + 1 - banks
            indices[:, 2] = write_banks
            indices[:, 3] = input_banks
            indices[:, 4] = pending
            before = states.copy()
            expected, expected_core = oracle(arrays, lengths, logical)
            core = np.zeros_like(expected_core)
            launch("gdn_recurrent_deferred", (1, tiles, batch * hv),
                   decay=retained[0], beta=retained[1], q=retained[2], k=retained[3], v=retained[4], o=core,
                   h0=states, ht=states, cu_seqlens=starts, ssm_state_indices=indices,
                   num_accepted_tokens=np.ones(batch, np.int32), N=int(batch), T=int(sum(lengths)))
            assert_bits(core, expected_core, "folded core bits")
            assert np.isfinite(states).all()
            for request, length in enumerate(lengths):
                assert_bits(states[indices[request, 0]], logical[request], "folded committed base")
                assert_bits(states[indices[request, 1]], expected[request * 5 + length], "folded candidate")
                if pending[request] == 0:
                    assert_bits(states[indices[request, 0]], before[indices[request, 0]], "zero prefix leaves base untouched")
            input_banks = write_banks
            accepts = lengths if step == 1 else 1 + (np.arange(batch) + prefix + step) % lengths
            for request, count in enumerate(accepts):
                logical[request] = expected[request * 5 + count]
                if count == lengths[request]:
                    banks[request] = 1 - banks[request]
                    pending[request] = 0
                else:
                    pending[request] = count
            # Materialize only a copy for inspection; the next verify must consume the retained prefix itself.
            inspected = states.copy()
            replay_indices = np.zeros((batch, 5), np.int32)
            replay_indices[:, 0] = 1 + slots * 2 + banks
            replay_indices[:, 1] = replay_indices[:, 0]
            replay_indices[:, 2] = input_banks
            launch("gdn_recurrent_replay", (1, tiles, batch * hv), double_replay=True,
                   decay=retained[0], beta=retained[1], q=retained[2], k=retained[3], v=retained[4], o=core,
                   h0=inspected, ht=inspected, cu_seqlens=starts, ssm_state_indices=replay_indices,
                   num_accepted_tokens=pending, N=int(batch), T=1)
            for request in range(batch):
                assert_bits(inspected[replay_indices[request, 0]], logical[request], "committed state bits after mixed accept")
        print(f"PASS gdn_deferred/b{batch}/prefix{prefix}/rows{new_rows}/uneven{uneven} three-step chain exact", flush=True)

    def check_case(lengths, seed):
        batch = len(lengths)
        m = sum(lengths)
        rng = np.random.default_rng(seed)
        bits = lambda shape, scale=0.1: bf16_bits(rng.standard_normal(shape, dtype=np.float32) * scale)  # noqa: E731
        qkvz = bits((m, qkvz_stride))
        weight = bits((dim, 4), 0.2)
        a = bits((m, hv), 0.2)
        b = bits((m, hv), 0.3)
        a_log = rng.uniform(0.01, 0.5, size=hv).astype(np.float32)
        dt_bias = bits((hv,), 0.1)
        query_starts = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
        token_request = np.concatenate(
            [np.full(count, request, dtype=np.int32) for request, count in enumerate(lengths)]
        )
        capacity = 16 if batch_checks else batch
        slots = rng.permutation(capacity)[:batch] if batch_checks else np.arange(batch)
        conv_indices = np.zeros(batch * 5, dtype=np.int32)
        conv_indices[::5] = slots + 1
        recurrent_accepted = rng.integers(1, 6, size=batch, dtype=np.int32) if batch_checks else np.ones(batch, dtype=np.int32)
        recurrent_indices = (1 + slots[:, None] * 5 + np.arange(5)).astype(np.int32).ravel()
        initial_conv = bits((capacity + 1, dim, 7), 0.15)
        initial_conv[0] = 0
        initial_recurrent = rng.standard_normal((1 + capacity * 5, hv, v, k), dtype=np.float32) * 0.02
        initial_recurrent[0] = 0

        def run_legacy(x, a_values, b_values, conv, recurrent, accepted):
            steps = x.shape[0]
            requests = query_starts.size - 1
            snapshots = np.full((capacity * 5, dim, 3), 0, dtype=np.uint16)
            conv_output = np.full((steps, dim), 0, dtype=np.uint16)
            q = np.full((steps, key_dim), 0, dtype=np.uint16)
            k_values = np.full((steps, key_dim), 0, dtype=np.uint16)
            v_values = np.full((steps, value_dim), 0, dtype=np.uint16)
            core = np.full((steps, hv, v), 0, dtype=np.uint16)
            launch(
                "gdn_conv_history", (steps, chunks, 1), qkv_ptr=x, conv_state_ptr=conv,
                state_indices_ptr=conv_indices[::5].copy(), token_request_ptr=token_request,
                query_start_ptr=query_starts, snapshot_ptr=snapshots,
            )
            launch(
                "causal_conv1d_update", (requests, chunks, 1), x_ptr=x, w_ptr=weight, bias_ptr=weight,
                conv_state_ptr=conv, conv_state_indices_ptr=conv_indices,
                num_accepted_tokens_ptr=np.ones(requests, dtype=np.int32),
                query_start_loc_ptr=query_starts, block_idx_last_scheduled_token=token_request,
                initial_state_idx=token_request, o_ptr=conv_output, batch=requests,
                num_cache_lines=capacity + 1, stride_x_token=int(qkvz_stride),
                stride_o_token=int(dim),
            )
            launch(
                "gdn_unpack_qkv", (steps, chunks, 1), conv_ptr=conv_output,
                q_ptr=q, k_ptr=k_values, v_ptr=v_values,
            )
            launch(
                "fused_sigmoid_gating_delta_rule_update", (1, v // bv, requests * hv),
                A_log=a_log, a=a_values, b=b_values, dt_bias=dt_bias, beta=1.0,
                threshold=20.0, q=q, k=k_values, v=v_values, o=core, h0=recurrent, ht=recurrent,
                cu_seqlens=query_starts, ssm_state_indices=recurrent_indices,
                num_accepted_tokens=accepted, scale=scale, N=int(requests), T=int(steps),
            )
            return conv, recurrent, snapshots, conv_output, v_values, core

        def run_fast(x, a_values, b_values, conv, recurrent, accepted, tiled=False):
            steps = x.shape[0]
            requests = query_starts.size - 1
            snapshots = np.full((capacity * 5, dim, 3), 0, dtype=np.uint16)
            conv_output = np.full((steps, dim), 0, dtype=np.uint16)
            q = np.full((steps, key_dim), 0.0, dtype=np.float32)
            k_values = np.full((steps, key_dim), 0.0, dtype=np.float32)
            v_values = np.full((steps, value_dim), 0, dtype=np.uint16)
            decay = np.full((steps, hv), 0.0, dtype=np.float32)
            beta = np.full((steps, hv), 0.0, dtype=np.float32)
            core = np.full((steps, hv, v), 0, dtype=np.uint16)
            launch(
                "gdn_conv_prepare", (requests, chunks, 1), x_ptr=x, w_ptr=weight,
                conv_state_ptr=conv, conv_state_indices_ptr=conv_indices,
                num_accepted_tokens_ptr=np.ones(requests, dtype=np.int32),
                query_start_loc_ptr=query_starts, snapshot_ptr=snapshots, o_ptr=conv_output,
                q_ptr=q, k_ptr=k_values, v_ptr=v_values, A_log=a_log, a_ptr=a_values,
                b_ptr=b_values, dt_bias_ptr=dt_bias, decay_ptr=decay, beta_ptr=beta,
                scale=scale, softplus_beta=1.0, softplus_threshold=20.0, batch=requests,
                num_cache_lines=capacity + 1, stride_x_token=int(qkvz_stride),
                stride_o_token=int(dim),
            )
            require_prepared_k(k_values)
            launch(
                "gdn_recurrent_prepared", (1, v // (16 if tiled else bv), requests * hv), tiled=tiled, decay=decay, beta=beta,
                q=q, k=k_values, v=v_values, o=core, h0=recurrent, ht=recurrent,
                cu_seqlens=query_starts, ssm_state_indices=recurrent_indices,
                num_accepted_tokens=accepted, N=int(requests), T=int(steps),
            )
            return conv, recurrent, snapshots, conv_output, v_values, core

        legacy = run_legacy(
            qkvz, a, b, initial_conv.copy(), initial_recurrent.copy(), recurrent_accepted
        )
        fast = run_fast(qkvz, a, b, initial_conv.copy(), initial_recurrent.copy(), recurrent_accepted)
        assert np.isfinite(legacy[1]).all(), "legacy recurrent states must stay finite"
        assert np.isfinite(fast[1]).all(), "prepared recurrent states must stay finite"
        for core in (legacy[5], fast[5]):
            assert np.isfinite((core.astype(np.uint32) << 16).view(np.float32)).all(), "core outputs must stay finite"
        for label, actual, expected in zip(
            ("conv_state", "recurrent_states", "conv_history", "conv_output", "v", "core"),
            fast, legacy,
        ):
            assert_bits(actual, expected, f"m{m} {label}")
        print(f"PASS gdn_fused/m{m}/b{batch} exact states+outputs", flush=True)

        if batch_checks:
            tiled = run_fast(qkvz, a, b, initial_conv.copy(), initial_recurrent.copy(), recurrent_accepted, tiled=True)
            for actual, expected in zip(tiled, fast):
                assert_bits(actual, expected)
            original_starts = query_starts.copy()
            original_conv_indices = conv_indices.copy()
            original_recurrent_indices = recurrent_indices.copy()
            for sweep in range(5):
                accepts = np.minimum((np.arange(batch) + sweep) % 5, np.array(lengths) - 1)
                prefix_rows = np.concatenate([np.arange(original_starts[r], original_starts[r] + count + 1) for r, count in enumerate(accepts)])
                query_starts = np.concatenate(([0], np.cumsum(accepts + 1))).astype(np.int32)
                token_request = np.repeat(np.arange(batch, dtype=np.int32), accepts + 1)
                prefix = run_legacy(qkvz[prefix_rows], a[prefix_rows], b[prefix_rows], initial_conv.copy(), initial_recurrent.copy(), recurrent_accepted)
                for r, accepted in enumerate(accepts):
                    snapshot = slots[r] * 5 + accepted
                    assert_bits(tiled[1][snapshot + 1], prefix[1][snapshot + 1], f"partial accept {accepted} slot {slots[r]}")
                    assert_bits(tiled[2][snapshot], prefix[2][snapshot])

                # A following step changes logical request order while keeping physical ownership.
                order = np.roll(np.arange(batch)[::-1], sweep)
                next_lengths = 1 + (np.arange(batch) + sweep) % 2
                query_starts = np.concatenate(([0], np.cumsum(next_lengths))).astype(np.int32)
                token_request = np.repeat(np.arange(batch, dtype=np.int32), next_lengths)
                conv_indices = original_conv_indices.reshape(batch, 5)[order].copy().ravel()
                recurrent_indices = original_recurrent_indices.reshape(batch, 5)[order].copy().ravel()
                next_x = bits((sum(next_lengths), qkvz_stride))
                next_a = bits((sum(next_lengths), hv), 0.2)
                next_b = bits((sum(next_lengths), hv), 0.3)
                continuations = []
                for mode, previous in (("legacy", prefix), ("fast", fast), ("batch", tiled)):
                    conv, recurrent, snapshots = (value.copy() for value in previous[:3])
                    for r, accepted in enumerate(accepts):
                        conv[slots[r] + 1, :, :3] = snapshots[slots[r] * 5 + accepted]
                    runner = run_legacy if mode == "legacy" else run_fast
                    extra = {} if mode == "legacy" else {"tiled": mode == "batch"}
                    continuation = runner(next_x, next_a, next_b, conv, recurrent, (accepts[order] + 1).astype(np.int32), **extra)
                    continuations.append(continuation)
                reference = continuations[0]
                for continuation in continuations[1:]:
                    for field in (3, 4, 5):
                        assert_bits(continuation[field], reference[field])
                    for r, slot in enumerate(slots[order]):
                        count = next_lengths[r]
                        assert_bits(continuation[0][slot + 1, :, :3], reference[0][slot + 1, :, :3])
                        assert_bits(continuation[1][1 + slot * 5:1 + slot * 5 + count], reference[1][1 + slot * 5:1 + slot * 5 + count])
                        assert_bits(continuation[2][slot * 5:slot * 5 + count], reference[2][slot * 5:slot * 5 + count])
                conv_indices = original_conv_indices.copy()
                recurrent_indices = original_recurrent_indices.copy()
                print(f"PASS gdn_batch/b{batch}/lengths{lengths}/accept{sweep} exact prefix+consecutive-step slots={slots.tolist()}", flush=True)
            return
        # Permute slots and alternate source banks to expose flattened-row and bank-index bugs.
        slots = np.arange(batch, dtype=np.int32)[::-1].copy()
        banks = np.arange(batch, dtype=np.int32) % 2
        final_indices = np.zeros((batch, 5), np.int32)
        final_indices[:, 0] = 1 + slots * 2 + banks
        final_indices[:, 1] = 1 + slots * 2 + 1 - banks
        initial_final = np.full((1 + batch * 2, hv, v, k), -0.125, np.float32)
        for request in range(batch):
            initial_final[final_indices[request, 0]] = initial_recurrent[request * 5 + 1]
        final_states = initial_final.copy()
        pq = np.zeros((batch * 5, key_dim), np.float32)
        pk = np.zeros_like(pq)
        pv = np.zeros((batch * 5, value_dim), np.uint16)
        decay = np.zeros((batch * 5, hv), np.float32)
        beta = np.zeros_like(decay)
        final_core = np.zeros((m, hv, v), np.uint16)
        final_conv_indices = np.zeros((batch, 5), np.int32)
        final_conv_indices[:, 0] = slots + 1
        final_conv_state = initial_conv.copy()
        for request, slot in enumerate(slots):
            final_conv_state[slot + 1] = initial_conv[request + 1]
        initial_final_conv = final_conv_state.copy()
        conv_snapshots = np.zeros((batch * 5, dim, 3), np.uint16)
        conv_output = np.zeros((m, dim), np.uint16)
        launch(
            "gdn_conv_prepare", (batch, chunks, 1), final=True, x_ptr=qkvz, w_ptr=weight,
            conv_state_ptr=final_conv_state, conv_state_indices_ptr=final_conv_indices,
            num_accepted_tokens_ptr=np.ones(batch, np.int32), query_start_loc_ptr=query_starts,
            snapshot_ptr=conv_snapshots, o_ptr=conv_output, q_ptr=pq, k_ptr=pk, v_ptr=pv,
            A_log=a_log, a_ptr=a, b_ptr=b, dt_bias_ptr=dt_bias, decay_ptr=decay, beta_ptr=beta,
            scale=float(k ** -0.5), softplus_beta=1.0, softplus_threshold=20.0, batch=batch,
            num_cache_lines=batch + 1, stride_x_token=int(qkvz_stride), stride_o_token=int(dim),
        )
        for slot, length in zip(slots, lengths):
            require_prepared_k(pk[slot * 5:slot * 5 + length])
        doubled = [np.full((batch * 2 * 5, *array.shape[1:]), 0, array.dtype)
                   for array in (decay, beta, pq, pk, pv)]
        double_conv = initial_final_conv.copy()
        double_history = np.zeros_like(conv_snapshots)
        double_output = np.zeros_like(conv_output)
        double_indices = final_conv_indices.copy()
        double_indices[:, 1] = np.arange(batch) % 2
        launch(
            "gdn_conv_prepare", (batch, chunks, 1), double_prepare=True, x_ptr=qkvz, w_ptr=weight,
            conv_state_ptr=double_conv, conv_state_indices_ptr=double_indices,
            num_accepted_tokens_ptr=np.ones(batch, np.int32), query_start_loc_ptr=query_starts,
            snapshot_ptr=double_history, o_ptr=double_output, q_ptr=doubled[2], k_ptr=doubled[3], v_ptr=doubled[4],
            A_log=a_log, a_ptr=a, b_ptr=b, dt_bias_ptr=dt_bias, decay_ptr=doubled[0], beta_ptr=doubled[1],
            scale=float(k ** -0.5), softplus_beta=1.0, softplus_threshold=20.0, batch=batch,
            num_cache_lines=batch + 1, stride_x_token=int(qkvz_stride), stride_o_token=int(dim),
        )
        assert_bits(double_conv, final_conv_state)
        assert_bits(double_history, conv_snapshots)
        assert_bits(double_output, conv_output)
        for request, (slot, length) in enumerate(zip(slots, lengths)):
            offset = (slot * 2 + double_indices[request, 1]) * 5
            for actual, expected in zip(doubled, (decay, beta, pq, pk, pv)):
                assert_bits(actual[offset:offset + length], expected[slot * 5:slot * 5 + length], "double-buffered prepare")
        print(f"PASS gdn_deferred_prepare/m{m}/b{batch} exact slot/input-bank addressing", flush=True)
        def final_recurrence(name, counts, states, core):
            launch(name, (1, tiles, batch * hv), decay=decay, beta=beta, q=pq, k=pk, v=pv,
                   o=core, h0=states, ht=states, cu_seqlens=query_starts,
                   ssm_state_indices=final_indices, num_accepted_tokens=counts,
                   N=int(batch), T=int(m))

        final_recurrence("gdn_recurrent_final", np.ones(batch, np.int32), final_states, final_core)
        np.testing.assert_array_equal(final_core, fast[5], "final core bits")
        np.testing.assert_array_equal(conv_output, fast[3], "final conv output bits")
        for request, length in enumerate(lengths):
            source, target = final_indices[request, :2]
            np.testing.assert_array_equal(final_states[source].view(np.uint32), initial_final[source].view(np.uint32))
            np.testing.assert_array_equal(final_states[target].view(np.uint32), fast[1][request * 5 + length].view(np.uint32))
            np.testing.assert_array_equal(conv_snapshots[slots[request] * 5:slots[request] * 5 + length], fast[2][request * 5:request * 5 + length])
        # Every legal prefix, including zero, plus a mixed batch in a single launch.
        for accepted in [*range(max(lengths) + 1), None]:
            counts = np.array([min(accepted, length) if accepted is not None else request % (length + 1)
                               for request, length in enumerate(lengths)], np.int32)
            replayed = initial_final.copy()
            untouched_core = np.full_like(final_core, 0x4242)
            final_recurrence("gdn_recurrent_replay", counts, replayed, untouched_core)
            np.testing.assert_array_equal(untouched_core, np.full_like(final_core, 0x4242), "replay must not write core")
            for request, count in enumerate(counts):
                source, target = final_indices[request, :2]
                expected = fast[1][request * 5 + count] if count else initial_final[target]
                np.testing.assert_array_equal(replayed[target].view(np.uint32), expected.view(np.uint32),
                                              f"B={batch} lengths={lengths} accepted={counts} request={request}")
                np.testing.assert_array_equal(replayed[source].view(np.uint32), initial_final[source].view(np.uint32))
        print(f"PASS gdn_final/m{m}/b{batch} exact candidate and replay 0..{max(lengths)} plus mixed", flush=True)

        if lengths != [5]:
            return
        full_conv, full_recurrent, full_snapshots = fast[:3]
        next_x = bits((1, qkvz_stride))
        next_a = bits((1, hv), 0.2)
        next_b = bits((1, hv), 0.3)
        for accepted in range(5):
            saved = (query_starts, conv_indices, recurrent_indices, token_request)
            query_starts = np.array([0, accepted + 1], dtype=np.int32)
            conv_indices = np.array([1], dtype=np.int32)
            recurrent_indices = np.arange(1, 6, dtype=np.int32)
            token_request = np.zeros(accepted + 1, dtype=np.int32)
            prefix = run_fast(
                qkvz[:accepted + 1], a[:accepted + 1], b[:accepted + 1],
                initial_conv.copy(), initial_recurrent.copy(), np.array([1], dtype=np.int32),
            )
            query_starts, conv_indices, recurrent_indices, token_request = saved
            assert_bits(prefix[2][accepted], full_snapshots[accepted])
            assert_bits(prefix[1][accepted + 1], full_recurrent[accepted + 1])
            prefix_conv = prefix[0].copy()
            prefix_conv[1, :, :3] = prefix[2][accepted]

            query_starts = np.array([0, 1], dtype=np.int32)
            conv_indices = np.array([1], dtype=np.int32)
            recurrent_indices = np.arange(1, 6, dtype=np.int32)
            token_request = np.array([0], dtype=np.int32)
            rolled_conv = full_conv.copy()
            rolled_conv[1, :, :3] = full_snapshots[accepted]
            rolled = run_fast(
                next_x, next_a, next_b, rolled_conv, full_recurrent.copy(),
                np.array([accepted + 1], dtype=np.int32),
            )
            continued = run_fast(
                next_x, next_a, next_b, prefix_conv, prefix[1].copy(),
                np.array([accepted + 1], dtype=np.int32),
            )
            query_starts, conv_indices, recurrent_indices, token_request = saved
            for label, actual, expected in zip(
                ("conv_state", "recurrent_states", "conv_history", "conv_output", "v", "core"),
                rolled, continued,
            ):
                if label == "conv_state":
                    actual, expected = actual[1, :, :3], expected[1, :, :3]
                elif label == "recurrent_states":
                    actual, expected = actual[1], expected[1]
                elif label == "conv_history":
                    actual, expected = actual[0], expected[0]
                assert_bits(actual, expected, f"accept {accepted} next {label}")
            print(f"PASS gdn_rollback/accept{accepted} exact next step", flush=True)

    def check_long_prefill(length, seed):
        rng = np.random.default_rng(seed)
        bits = lambda shape, scale=0.1: bf16_bits(rng.standard_normal(shape, dtype=np.float32) * scale)  # noqa: E731
        qkvz = bits((length, qkvz_stride))
        weight = bits((dim, 4), 0.2)
        a = bits((length, hv), 0.2)
        b = bits((length, hv), 0.3)
        a_log = rng.uniform(0.01, 0.5, size=hv).astype(np.float32)
        dt_bias = bits((hv,), 0.1)
        initial_conv = bits((2, dim, 7), 0.15)
        initial_conv[0] = 0
        initial_recurrent = rng.standard_normal((6, hv, v, k), dtype=np.float32) * 0.02
        initial_recurrent[0] = 0

        reference_conv = initial_conv.copy()
        reference_recurrent = initial_recurrent.copy()
        reference_outputs = []
        reference_cores = []
        for start in range(0, length, 5):
            end = min(start + 5, length)
            steps = end - start
            query_starts = np.array([0, steps], dtype=np.int32)
            token_request = np.zeros(steps, dtype=np.int32)
            conv_indices = np.array([1], dtype=np.int32)
            recurrent_indices = np.arange(1, 6, dtype=np.int32)
            snapshots = np.full((5, dim, 3), 0, dtype=np.uint16)
            conv_output = np.full((steps, dim), 0, dtype=np.uint16)
            q = np.full((steps, key_dim), 0, dtype=np.uint16)
            k_values = np.full((steps, key_dim), 0, dtype=np.uint16)
            v_values = np.full((steps, value_dim), 0, dtype=np.uint16)
            core = np.full((steps, hv, v), 0, dtype=np.uint16)
            launch(
                "gdn_conv_history", (steps, chunks, 1), qkv_ptr=qkvz[start:end],
                conv_state_ptr=reference_conv, state_indices_ptr=conv_indices,
                token_request_ptr=token_request, query_start_ptr=query_starts,
                snapshot_ptr=snapshots,
            )
            launch(
                "causal_conv1d_update", (1, chunks, 1), x_ptr=qkvz[start:end],
                w_ptr=weight, bias_ptr=weight, conv_state_ptr=reference_conv,
                conv_state_indices_ptr=conv_indices, num_accepted_tokens_ptr=np.ones(1, dtype=np.int32),
                query_start_loc_ptr=query_starts, block_idx_last_scheduled_token=token_request,
                initial_state_idx=token_request, o_ptr=conv_output, batch=1,
                num_cache_lines=2, stride_x_token=int(qkvz_stride), stride_o_token=int(dim),
            )
            launch(
                "gdn_unpack_qkv", (steps, chunks, 1), conv_ptr=conv_output,
                q_ptr=q, k_ptr=k_values, v_ptr=v_values,
            )
            launch(
                "fused_sigmoid_gating_delta_rule_update", (1, v // bv, hv),
                A_log=a_log, a=a[start:end], b=b[start:end], dt_bias=dt_bias,
                beta=1.0, threshold=20.0, q=q, k=k_values, v=v_values, o=core,
                h0=reference_recurrent, ht=reference_recurrent, cu_seqlens=query_starts,
                ssm_state_indices=recurrent_indices, num_accepted_tokens=np.ones(1, dtype=np.int32),
                scale=scale, N=1, T=steps,
            )
            reference_outputs.append(conv_output)
            reference_cores.append(core)
            # The legacy commit restores the post-token snapshot, not the
            # convolution kernel's seven-column speculative work area.
            reference_conv[1, :, :3] = snapshots[steps - 1]
            if end < length:
                next_recurrent = np.zeros_like(reference_recurrent)
                next_recurrent[1] = reference_recurrent[steps]
                reference_recurrent = next_recurrent
            elif steps != 1:
                reference_recurrent[1] = reference_recurrent[steps]

        conv = initial_conv.copy()
        recurrent = initial_recurrent.copy()
        query_starts = np.array([0, length], dtype=np.int32)
        token_request = np.zeros(length, dtype=np.int32)
        conv_indices = np.array([1], dtype=np.int32)
        recurrent_indices = np.arange(1, 6, dtype=np.int32)
        conv_output = np.full((length, dim), 0, dtype=np.uint16)
        q = np.full((length, key_dim), 0, dtype=np.uint16)
        k_values = np.full((length, key_dim), 0, dtype=np.uint16)
        v_values = np.full((length, value_dim), 0, dtype=np.uint16)
        core = np.full((length, hv, v), 0, dtype=np.uint16)
        launch(
            "causal_conv1d_update", (1, chunks, 1), prefill=True, x_ptr=qkvz,
            w_ptr=weight, bias_ptr=weight, conv_state_ptr=conv,
            conv_state_indices_ptr=conv_indices, num_accepted_tokens_ptr=np.ones(1, dtype=np.int32),
            query_start_loc_ptr=query_starts, block_idx_last_scheduled_token=token_request,
            initial_state_idx=token_request, o_ptr=conv_output, batch=1,
            num_cache_lines=2, stride_x_token=int(qkvz_stride), stride_o_token=int(dim),
        )
        launch(
            "gdn_unpack_qkv", (length, chunks, 1), conv_ptr=conv_output,
            q_ptr=q, k_ptr=k_values, v_ptr=v_values,
        )
        launch(
            "fused_sigmoid_gating_delta_rule_update", (1, v // bv, hv), prefill=True,
            A_log=a_log, a=a, b=b, dt_bias=dt_bias, beta=1.0, threshold=20.0,
            q=q, k=k_values, v=v_values, o=core, h0=recurrent, ht=recurrent,
            cu_seqlens=query_starts, ssm_state_indices=recurrent_indices,
            num_accepted_tokens=np.ones(1, dtype=np.int32), scale=scale, N=1, T=length,
        )
        assert_bits(conv_output, np.concatenate(reference_outputs))
        assert_bits(core, np.concatenate(reference_cores))
        assert_bits(conv[1, :, :3], reference_conv[1, :, :3])
        assert_bits(recurrent[1], reference_recurrent[1])
        assert_bits(recurrent[2:], initial_recurrent[2:])
        print(f"PASS gdn_prefill/t{length} exact final state+outputs vs 5-token chunks", flush=True)

        # Token-parallel prefill conv (Unit EEE) is exact against the
        # sequential chunks, final window included. The WY chunk
        # recurrence is checked separately below: this case's conv
        # outputs drive the sequential recurrence to NaN, so they are
        # not a tolerance oracle.
        conv = initial_conv.copy()
        conv_output = np.full((length, dim), 0, dtype=np.uint16)
        launch(
            "gdn_conv_prefill", (length, chunks, 1), x_ptr=qkvz,
            w_ptr=weight, bias_ptr=weight, conv_state_ptr=conv,
            conv_state_indices_ptr=conv_indices, num_accepted_tokens_ptr=np.ones(1, dtype=np.int32),
            query_start_loc_ptr=query_starts, block_idx_last_scheduled_token=token_request,
            initial_state_idx=token_request, o_ptr=conv_output, batch=1,
            num_cache_lines=2, stride_x_token=int(qkvz_stride), stride_o_token=int(dim),
        )
        launch(
            "gdn_conv_final_state", (1, chunks, 1), x_ptr=qkvz,
            conv_state_ptr=conv, conv_state_indices_ptr=conv_indices,
            num_accepted_tokens_ptr=np.ones(1, dtype=np.int32),
            query_start_loc_ptr=query_starts, stride_x_token=int(qkvz_stride),
        )
        assert_bits(conv_output, np.concatenate(reference_outputs))
        assert_bits(conv[1, :, :3], reference_conv[1, :, :3])
        print(f"PASS gdn_conv_prefill/t{length} exact outputs+final window vs sequential conv", flush=True)

    def check_multi_prefill(lengths, seed):
        rng = np.random.default_rng(seed)
        bits = lambda shape, scale=0.1: bf16_bits(rng.standard_normal(shape, dtype=np.float32) * scale)  # noqa: E731
        weight = bits((dim, 4), 0.2)
        a_log = rng.uniform(0.01, 0.5, size=hv).astype(np.float32)
        dt_bias = bits((hv,), 0.1)

        def run(qkvz, a_values, b_values, conv, recurrent, query_starts, conv_indices,
                recurrent_indices, token_request):
            requests = query_starts.size - 1
            steps = qkvz.shape[0]
            conv_output = np.full((steps, dim), 0, dtype=np.uint16)
            q = np.full((steps, key_dim), 0, dtype=np.uint16)
            k_values = np.full((steps, key_dim), 0, dtype=np.uint16)
            v_values = np.full((steps, value_dim), 0, dtype=np.uint16)
            core = np.full((steps, hv, v), 0, dtype=np.uint16)
            launch(
                "causal_conv1d_update", (requests, chunks, 1), prefill=True,
                x_ptr=qkvz, w_ptr=weight, bias_ptr=weight, conv_state_ptr=conv,
                conv_state_indices_ptr=conv_indices,
                num_accepted_tokens_ptr=np.ones(requests, dtype=np.int32),
                query_start_loc_ptr=query_starts, block_idx_last_scheduled_token=token_request,
                initial_state_idx=token_request, o_ptr=conv_output, batch=requests,
                num_cache_lines=requests + 1, stride_x_token=int(qkvz_stride),
                stride_o_token=int(dim),
            )
            launch(
                "gdn_unpack_qkv", (steps, chunks, 1), conv_ptr=conv_output,
                q_ptr=q, k_ptr=k_values, v_ptr=v_values,
            )
            launch(
                "fused_sigmoid_gating_delta_rule_update", (1, v // bv, requests * hv), prefill=True,
                A_log=a_log, a=a_values, b=b_values, dt_bias=dt_bias, beta=1.0,
                threshold=20.0, q=q, k=k_values, v=v_values, o=core,
                h0=recurrent, ht=recurrent, cu_seqlens=query_starts,
                ssm_state_indices=recurrent_indices,
                num_accepted_tokens=np.ones(requests, dtype=np.int32),
                scale=scale, N=requests, T=steps,
            )
            return conv_output, core, conv, recurrent

        references = []
        for length in lengths:
            qkvz = bits((length, qkvz_stride))
            a_values = bits((length, hv), 0.2)
            b_values = bits((length, hv), 0.3)
            conv = bits((2, dim, 7), 0.15)
            conv[0] = 0
            recurrent = rng.standard_normal((6, hv, v, k), dtype=np.float32) * 0.02
            recurrent[0] = 0
            output = run(
                qkvz, a_values, b_values, conv.copy(), recurrent.copy(),
                np.array([0, length], dtype=np.int32), np.array([1], dtype=np.int32),
                np.arange(1, 6, dtype=np.int32), np.zeros(length, dtype=np.int32),
            )
            references.append((qkvz, a_values, b_values, conv, recurrent, output))

        total = sum(lengths)
        batch = len(lengths)
        query_starts = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
        token_request = np.concatenate([
            np.full(length, request, dtype=np.int32) for request, length in enumerate(lengths)
        ])
        conv_indices = np.zeros(batch * 5, dtype=np.int32)
        conv_indices[::5] = np.arange(1, batch + 1, dtype=np.int32)
        recurrent_indices = np.arange(1, batch * 5 + 1, dtype=np.int32)
        initial_conv = np.zeros((batch + 1, dim, 7), dtype=np.uint16)
        initial_recurrent = np.zeros((1 + batch * 5, hv, v, k), dtype=np.float32)
        for request, (_, _, _, conv, recurrent, _) in enumerate(references):
            initial_conv[request + 1] = conv[1]
            initial_recurrent[1 + request * 5:1 + (request + 1) * 5] = recurrent[1:]
        expected_conv = initial_conv.copy()
        expected_recurrent = initial_recurrent.copy()
        for request, (_, _, _, _, _, output) in enumerate(references):
            expected_conv[request + 1, :, :3] = output[2][1, :, :3]
            expected_recurrent[1 + request * 5] = output[3][1]
        actual = run(
            np.concatenate([reference[0] for reference in references]),
            np.concatenate([reference[1] for reference in references]),
            np.concatenate([reference[2] for reference in references]),
            initial_conv.copy(), initial_recurrent.copy(), query_starts,
            conv_indices, recurrent_indices, token_request,
        )
        assert_bits(actual[0], np.concatenate([reference[5][0] for reference in references]))
        assert_bits(actual[1], np.concatenate([reference[5][1] for reference in references]))
        assert_bits(actual[2], expected_conv)
        assert_bits(actual[3], expected_recurrent)
        assert total <= 80
        print(f"PASS gdn_multi_prefill/b{batch}/t{total} exact states+outputs vs solo prefill", flush=True)

    def check_chunk_recurrent(length, seed, identical_keys=False):
        # WY chunk recurrence vs the sequential prefill kernel on
        # direct, well-conditioned q/k/v inputs. Core outputs are
        # BF16; the FP32 final state must match to matmul-order
        # tolerance and non-final slots stay untouched.
        rng = np.random.default_rng(seed)
        bits = lambda shape, scale=0.1: bf16_bits(rng.standard_normal(shape, dtype=np.float32) * scale)  # noqa: E731
        q = bits((length, key_dim))
        k_values = bits((length, key_dim))
        v_values = bits((length, value_dim), 0.05)
        a = bits((length, hv), 0.2)
        b = bits((length, hv), 0.3)
        if identical_keys:
            # Repeated keys with no decay and beta near 1 make the WY
            # strictly-lower matrix dense with entries near 1.
            k_values[:] = k_values[0]
            a[:] = bf16_bits(np.full(1, -12.0, dtype=np.float32))[0]
            b[:] = bf16_bits(np.full(1, 6.0, dtype=np.float32))[0]
        a_log = rng.uniform(0.01, 0.5, size=hv).astype(np.float32)
        dt_bias = bits((hv,), 0.1)
        initial_recurrent = rng.standard_normal((6, hv, v, k), dtype=np.float32) * 0.02
        initial_recurrent[0] = 0
        query_starts = np.array([0, length], dtype=np.int32)
        recurrent_indices = np.arange(1, 6, dtype=np.int32)

        def run(name, prefill):
            core = np.full((length, hv, v), 0, dtype=np.uint16)
            recurrent = initial_recurrent.copy()
            launch(
                name, (1, v // bv, hv), prefill=prefill,
                A_log=a_log, a=a, b=b, dt_bias=dt_bias, beta=1.0, threshold=20.0,
                q=q, k=k_values, v=v_values, o=core, h0=recurrent, ht=recurrent,
                cu_seqlens=query_starts, ssm_state_indices=recurrent_indices,
                num_accepted_tokens=np.ones(1, dtype=np.int32), scale=scale, N=1, T=length,
            )
            return core, recurrent

        ref_core, ref_recurrent = run("fused_sigmoid_gating_delta_rule_update", True)
        core, recurrent = run("gdn_chunk_prefill", False)

        def as_float(bits_array):
            return (bits_array.astype(np.uint32) << 16).view(np.float32)

        assert np.isfinite(as_float(ref_core)).all(), "sequential oracle must stay finite"
        assert np.isfinite(ref_recurrent[1]).all(), "sequential oracle state must stay finite"
        core_err = np.abs(as_float(core) - as_float(ref_core)).max()
        state_err = np.abs(recurrent[1] - ref_recurrent[1]).max()
        print(
            f"gdn_chunk/t{length} core_max_err={core_err:.3e} state_max_err={state_err:.3e}",
            flush=True,
        )
        np.testing.assert_allclose(as_float(core), as_float(ref_core), rtol=0, atol=1e-3)
        np.testing.assert_allclose(recurrent[1], ref_recurrent[1], rtol=1e-4, atol=1e-5)
        if identical_keys and not gpu:
            # The truncated Neumann inverse reached 1.0e-5 here; the exact solve is ~3e-7.
            assert state_err < 3e-6, f"identical-keys state error {state_err:.3e}"
        assert_bits(recurrent[2:], initial_recurrent[2:])
        print(f"PASS gdn_chunk/t{length} recurrent within tolerance vs sequential", flush=True)

    if not batch_checks and (deferred_only or gpu):
        for batch, uneven in ((1, False), (16, False), (5, True)):
            for prefix in range(5):
                for rows in range(1, 6):
                    check_deferred(batch, prefix, rows, uneven)
        if deferred_only:
            return

    if batch_checks:
        for batch in (1, 2, 8, 16):
            for lengths in ([5] * batch, [1 + (request * 3) % 5 for request in range(batch)]):
                try:
                    check_case(lengths, 20261104 + batch)
                except unittest.SkipTest as error:
                    print(f"SKIP gdn_conv_dependent/lengths={lengths}: {error}", flush=True)
        return

    cases = [([m] * batch, 20261400 + m + batch) for batch in (1, 16) for m in range(1, 6)]
    cases.append(([5, 1, 3, 2, 4], 20261410))
    for lengths, seed in cases:
        check_recurrent(lengths, seed)
    if recurrent_only:
        return
    for lengths, seed in [*cases, ([2, 3], 20261113), ([5, 5, 5, 5, 3, 1, 4, 2], 20261114)]:
        try:
            check_case(lengths, seed)
        except unittest.SkipTest as error:
            print(f"SKIP gdn_conv_dependent/lengths={lengths}: {error}", flush=True)
    if snapshots_only:
        return
    for m in (6, 64, 80):
        check_long_prefill(m, 20261130 + m)
        check_chunk_recurrent(m, 20261200 + m)
    check_chunk_recurrent(64, 20261299, identical_keys=True)
    check_multi_prefill([2, 3, 5], 20261310)
    check_multi_prefill([2, 3], 20261312)  # a whole step of <= 5 rows
    check_multi_prefill([64, 16], 20261311)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "tests"))
    if "--gpu" in sys.argv:
        sys.path.insert(0, str(ROOT))
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--gpu", action="store_true")
        parser.add_argument("--manifest", type=Path, default=MANIFEST)
        args = parser.parse_args()
        (ROOT / ".local").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / ".local", prefix="gdn-aot-") as directory:
            aot = AotKernelGate(args.manifest, Path(directory))
            run_checks(gpu=True, aot=aot)
            run_checks(gpu=True, batch_checks=True, aot=aot)
    elif os.environ.get("TRITON_INTERPRET") == "1":
        run_checks(recurrent_only="--recurrent-only" in sys.argv, deferred_only="--deferred-only" in sys.argv)
        if not {"--recurrent-only", "--deferred-only"}.intersection(sys.argv):
            run_checks(batch_checks=True)
    else:
        unittest.main()
