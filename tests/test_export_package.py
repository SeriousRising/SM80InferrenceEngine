import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from export_package import ExportError, export_package


def encode(dtype, shape, value):
    count = 1
    for dimension in shape:
        count *= dimension
    if dtype == 'BF16':
        return struct.pack('<H', value) * count
    if dtype == 'F32':
        return struct.pack('<f', value) * count
    if dtype in ('U8', 'F8_E4M3'):
        return bytes([value]) * count
    raise AssertionError(dtype)


def write_safetensors(path, tensors):
    entries = {}
    payload = bytearray()
    for name, (dtype, shape, data) in tensors.items():
        start = len(payload)
        payload.extend(data)
        entries[name] = {
            'dtype': dtype,
            'shape': list(shape),
            'data_offsets': [start, len(payload)],
        }
    header = json.dumps(entries, sort_keys=True, separators=(',', ':')).encode()
    header += b' ' * ((-len(header)) % 8)
    path.write_bytes(struct.pack('<Q', len(header)) + header + payload)


def make_checkpoint(root, qsa=False):
    hidden = 16
    hc_count = 2
    lowrank = 3
    value_heads = 2
    value_head_dim = 4
    qkv_rows = 2 * 4 + value_heads * value_head_dim
    z_rows = value_heads * value_head_dim
    intermediate = 16
    shared_intermediate = 8
    experts = 2
    prefix = f"model.language_model.layers.{3 if qsa else 0}"
    config = {
        'model_type': 'qwen4_exp',
        'quantization_config': {
            'config_groups': {
                'group_0': {
                    'weights': {'group_size': 16},
                },
            },
        },
        'text_config': {
            'hidden_size': hidden,
            'hc_count': hc_count,
            'hc_lowrank': lowrank,
            'linear_num_key_heads': 1,
            'linear_key_head_dim': 4,
            'linear_num_value_heads': value_heads,
            'linear_value_head_dim': value_head_dim,
            'linear_conv_kernel_dim': 4,
            'moe_intermediate_size': intermediate,
            'shared_expert_intermediate_size': shared_intermediate,
            'num_experts': experts,
        },
    }
    if qsa:
        config['text_config'].update({
            'layer_types': ['linear_attention'] * 3 + ['full_attention'],
            'num_attention_heads': 2,
            'num_key_value_heads': 1,
            'head_dim': 4,
            'indexer_n_heads': 1,
            'indexer_kv_heads': 1,
            'indexer_head_dim': 4,
        })
    (root / 'config.json').write_text(json.dumps(config, sort_keys=True))
    dense = {}

    def add(suffix, shape, bits=0x3F80):
        dense[f'{prefix}.{suffix}'] = ('BF16', shape, encode('BF16', shape, bits))

    for branch in ('attn_hyper_connection', 'mlp_hyper_connection'):
        add(f'{branch}.hc_norm.weight', (hc_count * hidden,))
        add(f'{branch}.input_mix_weight_down.weight', (lowrank, hc_count * hidden))
        add(f'{branch}.block_inject_weight.weight', (hc_count, hc_count * hidden))
        add(f'{branch}.input_mix_weight_up.weight', (hc_count * hidden, lowrank))
    if qsa:
        add('self_attn.q_proj.weight', (16, hidden), 0x3F00)
        add('self_attn.k_proj.weight', (4, hidden), 0x3E80)
        add('self_attn.v_proj.weight', (4, hidden), 0x3E00)
        add('self_attn.indexer.index_qk_proj.weight', (8, hidden), 0x3D80)
        add('self_attn.q_norm.weight', (4,))
        add('self_attn.k_norm.weight', (4,))
        add('self_attn.indexer.q_layernorm.weight', (4,))
        add('self_attn.indexer.k_layernorm.weight', (4,))
        add('self_attn.o_proj.weight', (hidden, 8))
    else:
        add('linear_attn.in_proj_qkv.weight', (qkv_rows, hidden))
        add('linear_attn.in_proj_z.weight', (z_rows, hidden), 0xBF00)
        add('linear_attn.in_proj_b.weight', (value_heads, hidden))
        add('linear_attn.in_proj_a.weight', (value_heads, hidden))
        add('linear_attn.conv1d.weight', (qkv_rows, 1, 4))
        add('linear_attn.dt_bias', (value_heads,))
        add('linear_attn.A_log', (value_heads,))
        add('linear_attn.norm.weight', (value_head_dim,))
        add('linear_attn.out_proj.weight', (hidden, z_rows))
    add('mlp.gate.weight', (experts, hidden))
    add('mlp.shared_expert_gate.weight', (1, hidden))
    add('mlp.shared_expert.gate_proj.weight', (shared_intermediate, hidden))
    add('mlp.shared_expert.up_proj.weight', (shared_intermediate, hidden))
    add('mlp.shared_expert.down_proj.weight', (hidden, shared_intermediate))
    write_safetensors(root / 'dense.safetensors', dense)

    routed = {}
    for expert in range(experts):
        for projection, shape in (
            ('gate_proj', (intermediate, hidden // 2)),
            ('up_proj', (intermediate, hidden // 2)),
            ('down_proj', (hidden, intermediate // 2)),
        ):
            count = 1
            for dimension in shape:
                count *= dimension
            weight = bytes((17 * (expert + 1) + index) % 256 for index in range(count))
            base = f'{prefix}.mlp.experts.{expert}.{projection}'
            routed[f'{base}.weight'] = ('U8', shape, weight)
            scale_shape = (shape[0], shape[1] * 2 // 16)
            routed[f'{base}.weight_scale'] = (
                'F8_E4M3',
                scale_shape,
                encode('F8_E4M3', scale_shape, 0x38),
            )
            global_scale = {'gate_proj': 0.5, 'up_proj': 0.25, 'down_proj': 0.125}[projection]
            routed[f'{base}.weight_scale_2'] = (
                'F32',
                (),
                encode('F32', (), global_scale + expert),
            )
    write_safetensors(root / 'experts.safetensors', routed)

    weight_map = {
        name: 'dense.safetensors'
        for name in dense
    }
    weight_map.update({
        name: 'experts.safetensors'
        for name in routed
    })
    (root / 'model.safetensors.index.json').write_text(json.dumps({
        'metadata': {'total_size': 0},
        'weight_map': weight_map,
    }, sort_keys=True))
    return {**dense, **routed}


def parse_package(data):
    header_end = data.index(b'end\n') + 4
    lines = data[:header_end].decode('ascii').splitlines()
    tensors = {}
    provenance = {}
    for line in lines:
        fields = line.split()
        if fields[0] == 'tensor':
            tensors[fields[1]] = {
                'dtype': fields[2],
                'shape': fields[3],
                'layout': fields[4],
                'offset': int(fields[5]),
                'byte_length': int(fields[6]),
                'sha256': fields[7],
            }
        elif fields[0] == 'provenance':
            provenance[fields[1]] = (fields[2], fields[3].split(','))
    return lines, tensors, provenance


def payload(data, descriptor):
    start = descriptor['offset']
    return data[start:start + descriptor['byte_length']]


class ExportPackageTests(unittest.TestCase):
    def test_synthetic_checkpoint_is_deterministic_and_preserves_layouts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / 'checkpoint'
            checkpoint.mkdir()
            sources = make_checkpoint(checkpoint)
            first = root / 'first.qep'
            second = root / 'second.qep'
            first_result = export_package(0, checkpoint, first)
            second_result = export_package(0, checkpoint, second)
            data = first.read_bytes()

            self.assertEqual(data, second.read_bytes())
            self.assertEqual(first_result['sha256'], second_result['sha256'])
            self.assertEqual(first_result['sha256'], hashlib.sha256(data).hexdigest())
            self.assertEqual(first_result['file_bytes'], len(data))
            self.assertEqual(first_result['tensor_count'], 25)

            lines, tensors, provenance = parse_package(data)
            self.assertEqual(lines[0], 'sm80-exec/v2')
            self.assertEqual(len(tensors), 25)
            self.assertEqual(len(provenance), 25)
            self.assertFalse(any(line.startswith('tokenizer') for line in lines))
            for name, descriptor in tensors.items():
                self.assertEqual(
                    descriptor['sha256'],
                    hashlib.sha256(payload(data, descriptor)).hexdigest(),
                    name,
                )
                self.assertEqual(descriptor['offset'] % 256, 0, name)

            prefix = 'model.language_model.layers.0'
            package = 'layers.0'
            qkvz = tensors[f'{package}.linear_attn.in_proj_qkvz.weight']
            self.assertEqual(qkvz['shape'], '24,16')
            self.assertEqual(
                payload(data, qkvz),
                sources[f'{prefix}.linear_attn.in_proj_qkv.weight'][2]
                + sources[f'{prefix}.linear_attn.in_proj_z.weight'][2],
            )
            ba = tensors[f'{package}.linear_attn.in_proj_ba.weight']
            self.assertEqual(
                payload(data, ba),
                sources[f'{prefix}.linear_attn.in_proj_b.weight'][2]
                + sources[f'{prefix}.linear_attn.in_proj_a.weight'][2],
            )
            self.assertEqual(
                payload(data, tensors[f'{package}.linear_attn.A_log']),
                struct.pack('<f', 1.0) * 2,
            )

            quantized = np.frombuffer(
                payload(data, tensors[f'{package}.linear_attn.in_proj_qkvz.sm80_w8a16_q']),
                dtype=np.int8,
            ).reshape(24, 16)
            scales = np.frombuffer(
                payload(data, tensors[f'{package}.linear_attn.in_proj_qkvz.sm80_w8a16_scale']),
                dtype='<f4',
            )
            np.testing.assert_array_equal(quantized[:16], 127)
            np.testing.assert_array_equal(quantized[16:], -127)
            np.testing.assert_array_equal(scales[:16], np.float32(1) / np.float32(127))
            np.testing.assert_array_equal(scales[16:], np.float32(0.5) / np.float32(127))

            w13_name = f'{package}.mlp.experts.w13_weight'
            w13 = tensors[w13_name]
            self.assertEqual((w13['dtype'], w13['shape'], w13['layout']), (
                'u8',
                '2,32,8',
                'modelopt-nvfp4-weight-v1',
            ))
            expected_w13 = b''.join(
                sources[f'{prefix}.mlp.experts.{expert}.{projection}.weight'][2]
                for expert in range(2)
                for projection in ('gate_proj', 'up_proj')
            )
            self.assertEqual(payload(data, w13), expected_w13)
            expected_globals = b''.join(
                sources[f'{prefix}.mlp.experts.{expert}.{projection}.weight_scale_2'][2]
                for expert in range(2)
                for projection in ('gate_proj', 'up_proj')
            )
            self.assertEqual(
                payload(data, tensors[f'{package}.mlp.experts.w13_weight_scale_2']),
                expected_globals,
            )
            transform, original_names = provenance[w13_name]
            self.assertEqual(transform, 'stack0-gate-up')
            self.assertEqual(original_names, [
                f'{prefix}.mlp.experts.{expert}.{projection}.weight'
                for expert in range(2)
                for projection in ('gate_proj', 'up_proj')
            ])

            self.assertIn(
                f"config_sha256 {hashlib.sha256((checkpoint / 'config.json').read_bytes()).hexdigest()}",
                lines,
            )
            for shard in ('dense.safetensors', 'experts.safetensors'):
                self.assertIn(
                    f"checkpoint {shard} {hashlib.sha256((checkpoint / shard).read_bytes()).hexdigest()}",
                    lines,
                )

    def test_qsa_layer_exports_attention_indexer_and_cache_states(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / 'checkpoint'
            checkpoint.mkdir()
            sources = make_checkpoint(checkpoint, qsa=True)
            result = export_package(3, checkpoint, root / 'layer3.qep')
            data = (root / 'layer3.qep').read_bytes()
            lines, tensors, provenance = parse_package(data)
            self.assertEqual(result['tensor_count'], 22)
            self.assertIn('shape qsa_decode 3 1 16 4', lines)
            self.assertIn('state qsa_key bf16 262144,2,256 qsa-paged-v1', lines)
            self.assertIn('state qsa_index_ring bf16 8,128 row-major', lines)
            self.assertIn('tolerance qsa_attention 0.02 0.02', lines)
            self.assertFalse(any('gdn' in line or 'w8a16' in line for line in lines))
            self.assertTrue(any(line.startswith('kernel qsa-sm80 v1 ') for line in lines))
            prefix = 'model.language_model.layers.3.self_attn'
            fused = tensors['layers.3.self_attn.qkv_index_proj.weight']
            self.assertEqual((fused['dtype'], fused['shape']), ('bf16', '32,16'))
            names = [f'{prefix}.{p}_proj.weight' for p in 'qkv'] + [f'{prefix}.indexer.index_qk_proj.weight']
            self.assertEqual(payload(data, fused), b''.join(sources[name][2] for name in names))
            self.assertEqual(provenance['layers.3.self_attn.qkv_index_proj.weight'], ('concat0', names))
            for name in ('q_norm', 'k_norm', 'indexer.q_layernorm', 'indexer.k_layernorm'):
                self.assertEqual(tensors[f'layers.3.self_attn.{name}.weight']['shape'], '4')
            self.assertEqual(tensors['layers.3.self_attn.o_proj.weight']['shape'], '16,8')
            self.assertEqual(tensors['layers.3.mlp.experts.w2_weight']['shape'], '2,16,8')

    def test_gdn_layers_other_than_zero_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / 'checkpoint'
            checkpoint.mkdir()
            make_checkpoint(checkpoint, qsa=True)
            with self.assertRaisesRegex(ExportError, 'GDN layer 0 and QSA'):
                export_package(2, checkpoint, Path(temporary) / 'bad.qep')

    def test_output_cannot_be_written_into_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / 'checkpoint'
            checkpoint.mkdir()
            make_checkpoint(checkpoint)
            with self.assertRaisesRegex(ExportError, 'outside the read-only checkpoint'):
                export_package(0, checkpoint, checkpoint / 'bad.qep')


if __name__ == '__main__':
    unittest.main()
