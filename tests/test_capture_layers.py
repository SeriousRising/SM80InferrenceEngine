"""Synthetic run of the vLLM capture overlay across layers 0-3 (GDN, PLE, QSA)."""

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import inspect_capture

CAPTURE = ROOT / "patches/vllm/capture/models/qwen4_exp/nvidia/layer0_capture.py"
HC, HIDDEN, TOKENS = 2, 3, 2


class T:
    """Numpy-backed stand-in for the torch.Tensor surface the capture uses."""

    def __init__(self, value):
        self.a = np.asarray(value)

    shape = property(lambda self: self.a.shape)
    dtype = property(lambda self: self.a.dtype)
    detach = cpu = lambda self: self
    numpy = lambda self: self.a
    float = lambda self: T(self.a.astype(np.float32))
    long = lambda self: T(self.a.astype(np.int64))
    numel = lambda self: self.a.size

    def reshape(self, *shape):
        return T(self.a.reshape(shape[0] if len(shape) == 1 else shape))

    def index_select(self, dim, index):
        return T(np.take(self.a, index.a, axis=dim))

    def transpose(self, first, second):
        return T(np.swapaxes(self.a, first, second))

    def split(self, sizes, dim=-1):
        if isinstance(sizes, int):  # torch: an int is the chunk size
            sizes = [sizes] * (self.a.shape[dim] // sizes)
        return [T(part) for part in np.split(self.a, np.cumsum(sizes)[:-1], axis=dim)]

    def __getitem__(self, key):
        key = tuple(k.a if isinstance(k, T) else k for k in key) if isinstance(key, tuple) else (
            key.a if isinstance(key, T) else key
        )
        return T(self.a[key])

    __ge__ = lambda self, other: T(self.a >= other)
    __floordiv__ = lambda self, other: T(self.a // other)
    __mod__ = lambda self, other: T(self.a % other)


def ns(**kwargs):
    return types.SimpleNamespace(**kwargs)


def gdn_metadata():
    return ns(
        num_prefills=0, num_prefill_tokens=0, num_decodes=0, num_decode_tokens=0,
        num_spec_decodes=1, num_spec_decode_tokens=TOKENS, num_actual_tokens=TOKENS,
        has_initial_state=None, spec_query_start_loc=T([0, TOKENS]),
        non_spec_query_start_loc=None, spec_state_indices_tensor=T([[1, 2]]),
        non_spec_state_indices_tensor=None, spec_sequence_masks=T([True]),
        spec_token_indx=T([0, 1]), non_spec_token_indx=T(np.zeros(0, np.int32)),
        num_accepted_tokens=T([1]), prefill_state_indices=None,
        prefill_has_initial_state=None,
    )


class FakeKvProj:
    output_sizes = [HC * HIDDEN, HIDDEN]

    def __init__(self):
        self.hooks = []

    def register_forward_hook(self, hook):
        self.hooks.append(hook)
        return ns(remove=lambda: self.hooks.remove(hook))

    def __call__(self, x):
        output = (T(np.tile(x.a[:, :1], (1, HC * HIDDEN + HIDDEN))), None)
        for hook in self.hooks:
            hook(self, (x,), output)
        return output


class FakePLE:
    prefix = "model.layers.1.ple"

    def __init__(self):
        self.kv_cache = (T(np.arange(4 * HC * HIDDEN * 5, dtype=np.float32).reshape(4, 5, HC * HIDDEN)),)
        self.kv_proj = FakeKvProj()
        embedding = ns(weight_scale=T([0.5]))
        self.ple_embedding = ns(
            ngram_embedding=embedding,
            compute_ngram_ids=lambda ids, qsl, ctx: T(np.stack([ids.a * 7, ids.a * 11], -1)),
        )

    def _dequantize_embeddings(self, embeddings, dtype):
        return T(embeddings.a * 0.5)

    def _short_conv(self, inputs, residual, outer):
        residual.a += outer.a
        self.kv_cache[0].a[3] += 1.0

    def forward(self, hidden, ids, qsl, ctx):
        embeddings = self._dequantize_embeddings(T(np.ones((TOKENS, 4))), "bf16")
        key, value = self.kv_proj(embeddings)[0].split(self.kv_proj.output_sizes)
        gated = T(hidden.a * 2)
        self._short_conv(T(hidden.a + 1), gated, hidden)
        return gated


class FakeQSA:
    layer_name = "model.layers.3.self_attn.attn"

    def __init__(self):
        # [block, kv-pair, block_size, head*2]: transpose(1, 2) then split by head size.
        self.kv_cache = T(np.zeros((2, 1, 4, 4), np.float32))
        self.impl = ns(head_size=2)
        self.topk_indices_buffer = T(np.full((8, 3), -1, np.int32))
        self.indexer = ns(
            skip_topk=False,
            raw_key_cache=ns(prefix="model.layers.3.self_attn.indexer.raw_key_cache",
                             key_cache=T(np.zeros((2, 4, 1, 2), np.float32))),
            compressed_key_cache=ns(prefix="model.layers.3.self_attn.indexer.compressed_key_cache",
                                    kv_cache=T(np.zeros((2, 4, 1, 2), np.float32))),
        )

    def _run_qsa(self, projected_qk, positions, query, key, value, output, gate):
        self.kv_cache.a[1, 0, 1:3] = 9.0
        self.indexer.raw_key_cache.key_cache.a[0, 1:3] = 4.0
        self.topk_indices_buffer.a[:TOKENS, 0] = [0, 1]
        output.a[:] = 3.0

    def forward(self, positions, hidden_states):
        q = T(np.ones((TOKENS, 2, 2), np.float32))
        output = T(np.zeros((TOKENS, 2, 2), np.float32))
        self._run_qsa(T(np.ones((TOKENS, 5))), positions, q, q, q, output, T(np.ones((TOKENS, 4))))
        return T(output.a.reshape(TOKENS, -1)[:, :HIDDEN])


def qsa_metadata():
    slots = T(np.array([5, 6], np.int64))
    return ns(num_actual_tokens=TOKENS, max_query_len=TOKENS, slot_mapping=slots,
              block_table=T([[0, 1]]), seq_lens=T([7]), query_start_loc=T([0, TOKENS]),
              token_to_req=T([0, 0]))


def prefill_metadata(has_initial):
    return ns(
        num_prefills=1, num_prefill_tokens=TOKENS, num_decodes=0, num_decode_tokens=0,
        num_spec_decodes=0, num_spec_decode_tokens=0, num_actual_tokens=TOKENS,
        has_initial_state=T([has_initial]), spec_query_start_loc=None,
        non_spec_query_start_loc=T([0, TOKENS]), spec_state_indices_tensor=None,
        non_spec_state_indices_tensor=T([1]), spec_sequence_masks=None,
        spec_token_indx=None, non_spec_token_indx=T([0, 1]),
        num_accepted_tokens=None, prefill_state_indices=T([1]),
        prefill_has_initial_state=T([has_initial]),
    )


def load_capture(directory, layers, full=None, metadata=None, extra_env=None):
    if metadata is None and isinstance(full, dict):
        metadata, full = full, None
    vllm = types.ModuleType("vllm")
    forward_context = types.ModuleType("vllm.forward_context")
    mamba_utils = types.ModuleType("vllm.model_executor.layers.mamba.mamba_utils")
    mamba_utils.is_conv_state_dim_first = lambda: True
    metadata = metadata if metadata is not None else {
        "model.layers.0.linear_attn": gdn_metadata(),
        "model.layers.1.linear_attn": gdn_metadata(),
        "model.layers.2.linear_attn": gdn_metadata(),
        FakePLE.prefix: ns(num_prefills=0, num_decodes=0, num_spec_decodes=1, num_actual_tokens=TOKENS,
                           spec_state_indices_tensor=T([[3, 0]]), state_indices_tensor=None,
                           num_accepted_tokens=T([1])),
        FakeQSA.layer_name: qsa_metadata(),
        "model.layers.3.self_attn.indexer.raw_key_cache": ns(slot_mapping=T([1, 2]), token_to_req=T([0, 0])),
        "model.layers.3.self_attn.indexer.compressed_key_cache": ns(slot_mapping=T([-1, 2])),
    }
    forward_context.get_forward_context = lambda: ns(attn_metadata=metadata)
    modules = {
        "vllm": vllm,
        "vllm.forward_context": forward_context,
        "vllm.model_executor": types.ModuleType("vllm.model_executor"),
        "vllm.model_executor.layers": types.ModuleType("vllm.model_executor.layers"),
        "vllm.model_executor.layers.mamba": types.ModuleType("vllm.model_executor.layers.mamba"),
        "vllm.model_executor.layers.mamba.mamba_utils": mamba_utils,
    }
    env = {"SM80_CAPTURE_DIR": str(directory), "SM80_CAPTURE_LAYERS": str(layers),
           "SM80_CAPTURE_STEPS": "1", **(extra_env or {})}
    if full is not None:
        env["SM80_CAPTURE_FULL_LAYERS"] = full
    stack = contextlib.ExitStack()
    stack.enter_context(mock.patch.dict(sys.modules, modules))
    stack.enter_context(mock.patch.dict(os.environ, env))
    spec = importlib.util.spec_from_file_location("layer0_capture_under_test", CAPTURE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, stack


class FakeLayer:
    """Mirrors the capture hooks of the overlay's Qwen4ExpDecoderLayer.forward."""

    def __init__(self, capture, index, layer_type):
        self.capture, self.layer_idx, self.layer_type = capture, index, layer_type
        self.config = ns(hc_count=HC, hidden_size=HIDDEN, num_hidden_layers=48)
        self.ple = FakePLE() if index == 1 else None
        self.self_attn = FakeQSA() if layer_type == "full_attention" else None
        self.prefix = f"model.layers.{index}.linear_attn"
        self.kv_cache = (T(np.arange(4 * 6 * 3, dtype=np.float32).reshape(4, 6, 3)),
                         T(np.ones((4, 2, 2), np.float32)))
        self.experts = ns(router=ns(_compute_routing=lambda hidden, router_logits: (
            T(np.full((TOKENS, 2), 0.5, np.float32)), T(np.array([[1, 2], [3, 4]], np.int32)))))

    def forward(self, streams, pending):
        c = self.capture
        positions = T(np.arange(TOKENS, dtype=np.int64) + getattr(self, "position_offset", 0))
        # Real captures pad query_start_loc to max_num_seqs+1 entries.
        padded = np.concatenate([[0, TOKENS], np.full(15, TOKENS)]).astype(np.int32)
        qsl = T(np.asarray(getattr(self, "qsl", None) if getattr(self, "qsl", None) is not None else padded, np.int32))
        c.capture_layer_start(self, streams, pending, None if pending is None else T(np.ones((TOKENS, HC))),
                              positions, qsl, T(np.array([5, 6], np.int64)))
        if self.ple is not None:
            with c.capture_ple(self, streams, T([5, 6]), qsl, T([[1, 2]])) if c.capture_active() else contextlib.nullcontext():
                streams = self.ple.forward(streams, T([5, 6]), qsl, T([[1, 2]]))
        if self.self_attn is not None:
            with c.capture_qsa(self.self_attn) if c.capture_active() else contextlib.nullcontext():
                attn = self.self_attn.forward(positions, None)
        else:
            c.capture_gdn_before(self)
            self.kv_cache[1].a[1:3] += 1.0
            c.capture_gdn_after(self)
            attn = T(np.full((TOKENS, HIDDEN), 2.0, np.float32))
        c.capture_attention_output(attn)
        with c.capture_router(self) if c.capture_active() else contextlib.nullcontext():
            self.experts.router._compute_routing(None, T(np.zeros((TOKENS, 8), np.float32)))
        out = T(streams.a + 1)
        block = T(np.full((TOKENS, HIDDEN), float(self.layer_idx), np.float32))
        c.capture_layer_finish(self, out, block, T(np.zeros((TOKENS, HC), np.float32)))
        return out, block


def run_model(capture, position_offset=0, qsl=None):
    layers = [FakeLayer(capture, index, kind) for index, kind in enumerate(
        ["linear_attention"] * 3 + ["full_attention", "linear_attention"])]
    for layer in layers:
        layer.position_offset = position_offset
        layer.qsl = qsl
    streams = T(np.zeros((TOKENS, HC * HIDDEN), np.float32))
    pending = None
    for layer in layers:
        streams, pending = layer.forward(streams, pending)
    # model.forward on a non-last PP rank: materialize, then the step is written.
    capture.capture_step_end(layers[0].config, T(streams.a * 10))


class CaptureLayersTest(unittest.TestCase):
    def capture(self, layers, full=None):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (directory / "ARM").touch()
        capture, stack = load_capture(directory, layers, full)
        with stack:
            run_model(capture)
            self.assertFalse(capture.capture_active())
        npz = directory / "decode_000000.npz"
        with np.load(npz) as data:
            arrays = {name: data[name] for name in data.files}
        return arrays, json.loads(npz.with_suffix(".json").read_text()), directory


    def test_rank1_first_layer_final_and_logits(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (directory / "ARM").touch()
        metadata = {
            "model.layers.24.linear_attn": gdn_metadata(),
            "model.layers.25.linear_attn": gdn_metadata(),
        }
        env = {"SM80_CAPTURE_FIRST_LAYER": "24", "SM80_CAPTURE_FINAL": "1",
               "SM80_CAPTURE_LOGITS_TOPK": "3"}
        capture, stack = load_capture(directory, "24-25", metadata=metadata, extra_env=env)
        with stack:
            streams = T(np.zeros((TOKENS, HC * HIDDEN), np.float32))
            pending = None
            for index in (24, 25):
                layer = FakeLayer(capture, index, "linear_attention")
                layer.prefix = f"model.layers.{index}.linear_attn"
                # The fake model ends at layer 25, so FINAL can legally defer the write.
                layer.config = ns(hc_count=HC, hidden_size=HIDDEN, num_hidden_layers=26)
                streams, pending = layer.forward(streams, pending)
            config = ns(hc_count=HC, hidden_size=HIDDEN, num_hidden_layers=26)
            capture.capture_step_end(config)  # last rank: FINAL defers the write
            self.assertTrue(capture.capture_active())
            capture.capture_final(config, streams, T(np.ones((TOKENS, HIDDEN), np.float32)))
            logits = np.zeros((TOKENS, 10), np.float32)  # one sampled row per fake token
            logits[0, 7] = logits[1, 3] = 5.0
            capture.capture_logits(T(logits))
            self.assertFalse(capture.capture_active())
        with np.load(directory / "rank24" / "decode_000000.npz") as data:
            arrays = {name: data[name] for name in data.files}
        self.assertIn("layer24_input_streams", arrays)
        self.assertIn("layer25_output_pending_block", arrays)
        self.assertNotIn("input_streams", arrays)
        self.assertEqual(arrays["final_sample"].shape, (TOKENS, HIDDEN))
        self.assertEqual(arrays["final_multi"].shape, (TOKENS, HC, HIDDEN))
        self.assertEqual(arrays["logits_topk_ids"].shape, (TOKENS, 3))
        self.assertEqual(arrays["logits_topk_ids"][0, 0], 7)
        self.assertEqual(arrays["logits_last"].shape, (10,))
        np.testing.assert_array_equal(arrays["logits_argmax"], [7, 3])


    def test_capture_final_requires_the_last_model_layer(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (directory / "ARM").touch()
        metadata = {"model.layers.24.linear_attn": gdn_metadata()}
        env = {"SM80_CAPTURE_FIRST_LAYER": "24", "SM80_CAPTURE_FINAL": "1"}
        capture, stack = load_capture(directory, "24-25", metadata=metadata, extra_env=env)
        with stack:
            layer = FakeLayer(capture, 24, "linear_attention")
            streams = T(np.zeros((TOKENS, HC * HIDDEN), np.float32))
            with self.assertRaisesRegex(RuntimeError, "SM80_CAPTURE_FINAL"):
                layer.forward(streams, None)

    def test_single_layer_default_keeps_layer0_names(self):
        arrays, sidecar, _ = self.capture(1)
        self.assertEqual(sidecar["layers"], {"0": "linear_attention"})
        self.assertFalse([name for name in arrays if name.startswith("layer")])
        for name in ("input_streams", "spec_gdn_conv_before", "spec_gdn_recurrent_after",
                     "spec_state_indices", "router_logits", "output_pending_block", "attn_output"):
            self.assertIn(name, arrays)
        self.assertEqual(arrays["input_streams"].shape, (TOKENS, HC, HIDDEN))

    def test_four_layers_prefix_gdn_ple_and_qsa_arrays(self):
        arrays, sidecar, directory = self.capture(4)
        self.assertEqual(sidecar["format"], "sm80-layer0-capture/v1")
        self.assertEqual(sidecar["layers"], {"0": "linear_attention", "1": "linear_attention",
                                             "2": "linear_attention", "3": "full_attention"})
        self.assertFalse([name for name in arrays if name.startswith("layer04_")])
        for layer in (1, 2):
            p = f"layer{layer:02d}_"
            for name in ("input_streams", "input_pending_block", "spec_state_indices",
                         "spec_gdn_conv_before", "spec_gdn_recurrent_before", "spec_gdn_recurrent_after",
                         "router_logits", "router_indices", "router_weights", "output_streams",
                         "output_pending_block", "output_pending_injection"):
                self.assertIn(p + name, arrays)
            np.testing.assert_array_equal(arrays[p + "output_pending_block"], float(layer))
            np.testing.assert_array_equal(
                arrays[p + "spec_gdn_recurrent_after"] - arrays[p + "spec_gdn_recurrent_before"], 1.0)
        # Entry pending at layer 1 is layer 0's MoE output.
        np.testing.assert_array_equal(arrays["layer01_input_pending_block"], arrays["output_pending_block"])
        ple = {name[len("layer01_"):]: value for name, value in arrays.items()
               if name.startswith("layer01_ple_")}
        np.testing.assert_array_equal(ple["ple_ngram_ids"], [[35, 55], [42, 66]])
        np.testing.assert_array_equal(ple["ple_embeddings"], ple["ple_embeddings_raw"] * 0.5)
        np.testing.assert_array_equal(ple["ple_embedding_scale"], [0.5])
        self.assertEqual(ple["ple_key"].shape, (TOKENS, HC * HIDDEN))
        self.assertEqual(ple["ple_value"].shape, (TOKENS, HIDDEN))
        np.testing.assert_array_equal(ple["ple_spec_state_indices"], [[3, 0]])
        np.testing.assert_array_equal(ple["ple_spec_conv_after"][0, 0] - ple["ple_spec_conv_before"][0, 0], 1.0)
        np.testing.assert_array_equal(ple["ple_spec_conv_after"][0, 1], ple["ple_spec_conv_before"][0, 1])
        self.assertEqual(ple["ple_output_streams"].shape, (TOKENS, HC, HIDDEN))
        q = {name[len("layer03_"):]: value for name, value in arrays.items() if name.startswith("layer03_")}
        for name in ("input_streams", "qsa_query", "qsa_key", "qsa_value", "qsa_projected_qk",
                     "qsa_main_slot_mapping", "qsa_main_block_table", "router_weights", "output_streams"):
            self.assertIn(name, q)
        self.assertNotIn("spec_gdn_conv_before", q)
        np.testing.assert_array_equal(q["qsa_kv_written_slots"], [5, 6])
        np.testing.assert_array_equal(q["qsa_kv_written_key"], 9.0)
        np.testing.assert_array_equal(q["qsa_kv_written_value"], 9.0)
        np.testing.assert_array_equal(q["qsa_raw_key_written"], 4.0)
        np.testing.assert_array_equal(q["qsa_compressed_key_written_slots"], [2])
        np.testing.assert_array_equal(q["qsa_selected"][:, 0], [0, 1])
        np.testing.assert_array_equal(q["qsa_attn_output"], 3.0)
        np.testing.assert_array_equal(q["qsa_kv_scale"], [1.0, 1.0])
        self.assertTrue(sidecar["arrays"]["layer03_qsa_query"]["meaning"].startswith("Layer 3:"))
        allowed = {np.dtype(t) for t in ("float32", "float64", "int32", "int64", "bool")}
        self.assertFalse({name: v.dtype for name, v in arrays.items() if v.dtype not in allowed})

        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(inspect_capture.main([str(directory)]), 0)
        self.assertIn("layers [0, 1, 2, 3]", stdout.getvalue())
        self.assertIn("== decode_000000 layer 3 (full_attention)", stdout.getvalue())

    def test_layer_lists_and_light_layers_keep_only_boundary_arrays(self):
        arrays, sidecar, directory = self.capture("0-1,3-4", full="3")
        self.assertEqual(sorted(sidecar["layers"]), ["0", "1", "3", "4"])
        self.assertEqual(sidecar["light_layers"], [1, 4])
        np.testing.assert_array_equal(arrays["input_ids"], [5, 6])
        self.assertEqual(arrays["rank_output"].shape, (TOKENS, HC, HIDDEN))
        boundary = ("input_streams", "input_pending_block", "input_pending_injection", "output_streams",
                    "output_pending_block", "output_pending_injection", "router_logits", "router_indices",
                    "router_weights", "attn_output", "input_positions")
        for layer in (1, 4):
            names = {name[len(f"layer{layer:02d}_"):] for name in arrays if name.startswith(f"layer{layer:02d}_")}
            self.assertEqual(names, set(boundary), layer)
            # A skipped layer (2) must not overwrite the light layer's arrays.
            np.testing.assert_array_equal(arrays[f"layer{layer:02d}_output_pending_block"], float(layer))
        self.assertFalse([name for name in arrays if name.startswith("layer02_")])
        self.assertIn("layer03_qsa_selected", arrays)
        self.assertIn("spec_gdn_recurrent_after", arrays)  # layer 0 is always full
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(inspect_capture.main([str(directory)]), 0)
        self.assertIn("layers [0, 1, 3, 4]", stdout.getvalue())

    def test_layer_list_grammar(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        capture, stack = load_capture(directory, "0-23")
        with stack:
            self.assertEqual(capture.parse_layers("4"), {0, 1, 2, 3})
            self.assertEqual(capture.parse_layers("0-23"), set(range(24)))
            self.assertEqual(capture.parse_layers("0-3, 7,20-23"), {0, 1, 2, 3, 7, 20, 21, 22, 23})
            self.assertEqual(capture.parse_layers("5-5"), {5})
            self.assertEqual(capture.parse_layers("3", count=False), {3})
            for bad in ("3-1", "x", "1-"):
                with self.assertRaises(ValueError):
                    capture.parse_layers(bad)
            self.assertEqual(capture._FULL_LAYERS, set(range(24)))

    def test_every_prefill_chunk_is_recorded_until_first_decode(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (directory / "ARM").touch()
        metadata = {"model.layers.0.linear_attn": prefill_metadata(False)}
        capture, stack = load_capture(directory, 1, metadata)
        with stack:
            run_model(capture)
            metadata["model.layers.0.linear_attn"] = prefill_metadata(True)
            run_model(capture)
            metadata["model.layers.0.linear_attn"] = gdn_metadata()
            run_model(capture)
            # A prefill after decoding started belongs to another request: not recorded.
            metadata["model.layers.0.linear_attn"] = prefill_metadata(True)
            run_model(capture)
        stems = sorted(path.stem for path in directory.glob("*.npz"))
        self.assertEqual(stems, ["decode_000000", "prefill_000000", "prefill_000001"])
        for index, has_initial in ((0, False), (1, True)):
            stem = f"prefill_{index:06d}"
            sidecar = json.loads((directory / f"{stem}.json").read_text())
            self.assertEqual(sidecar["step"], {"kind": "prefill", "index": index})
            self.assertEqual(sidecar["prefill_chunk"]["index"], index)
            with np.load(directory / f"{stem}.npz") as data:
                self.assertEqual(int(data["prefill_chunk_index"]), index)
                np.testing.assert_array_equal(data["prefill_has_initial_state"], [has_initial])
                np.testing.assert_array_equal(data["prefill_state_indices"], [1])
                np.testing.assert_array_equal(data["non_spec_state_indices"], [1])
                self.assertIn("query_start_loc", data.files)
                self.assertIn("input_positions", data.files)
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(inspect_capture.main([str(directory)]), 0)
        self.assertIn("2 prefill chunk(s), 1 decode step(s)", stdout.getvalue())

    def test_multi_request_step_is_rejected(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (directory / "ARM").touch()
        capture, stack = load_capture(directory, 1)
        with stack, self.assertRaisesRegex(RuntimeError, "one armed request per step, found 2"):
            run_model(capture, qsl=[0, 1, TOKENS])

    def test_inspect_reports_missing_layer(self):
        _, _, directory = self.capture(4)
        sidecar = directory / "decode_000000.json"
        data = json.loads(sidecar.read_text())
        data["layers"]["5"] = "linear_attention"
        sidecar.write_text(json.dumps(data))
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(inspect_capture.main([str(directory)]), 1)
        self.assertIn("MISSING layers [5]", stdout.getvalue())

    def test_inspect_reads_pre_multi_layer_capture(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        np.savez(directory / "prefill_000000.npz", input_streams=np.zeros((3, HC, HIDDEN), np.float32))
        (directory / "prefill_000000.json").write_text(
            json.dumps({"format": "sm80-layer0-capture/v1", "step": {"kind": "prefill", "index": 0}}))
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(inspect_capture.main([str(directory)]), 0)
        self.assertIn("prefill_000000: prefill layers [0]", stdout.getvalue())
        self.assertIn("input_streams", stdout.getvalue())

    def test_inspect_lists_rank_subdirectory(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        rank = directory / "rank24"
        rank.mkdir()
        np.savez(rank / "decode_000000.npz",
                 layer24_input_streams=np.zeros((3, HC, HIDDEN), np.float32),
                 final_sample=np.zeros((3, HIDDEN), np.float32))
        (rank / "decode_000000.json").write_text(json.dumps(
            {"format": "sm80-layer0-capture/v1", "step": {"kind": "decode", "index": 0},
             "layers": {"24": "linear_attention"}}))
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(inspect_capture.main([str(directory)]), 0)
        self.assertIn("rank24/decode_000000: decode layers [24]", stdout.getvalue())
        self.assertIn("final_sample", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
