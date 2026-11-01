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


def make_checkpoint(root, layers=(0,), ple_layer=None):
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
    if ple_layer is not None:
        config['text_config'].update({
            'layer_types': ['linear_attention'] * 3 + ['full_attention'],
            'ple_layer_ids': [ple_layer + 1],
            'ple_embed_dim': 8,
            'ngram_size': 3,
            'heads_per_ngram': 2,
            'ple_conv_kernel_size': 4,
            'split_ngram_parts': 2,
            'make_ngram_vocab_size_divisible_by': 4,
            'ple_embedding_dtype': 'float8_e4m3fn',
            'eos_token_id': 7,
        })
    (root / 'config.json').write_text(json.dumps(config, sort_keys=True))
    dense = {}
    routed = {}
    for layer in layers:
        add_layer(dense, routed, f'model.language_model.layers.{layer}', hidden, hc_count, lowrank,
                  value_heads, value_head_dim, qkv_rows, z_rows, intermediate, shared_intermediate, experts)
    write_safetensors(root / 'dense.safetensors', dense)
    write_safetensors(root / 'experts.safetensors', routed)
    weight_map = {name: 'dense.safetensors' for name in dense}
    weight_map.update({name: 'experts.safetensors' for name in routed})
    ple = {}
    if ple_layer is not None:
        prefix = f'model.language_model.layers.{ple_layer}.ple'
        width = hc_count * hidden
        ple[f'{prefix}.key_proj.weight'] = ('BF16', (width, 8), encode('BF16', (width, 8), 0x3F00))
        ple[f'{prefix}.value_proj.weight'] = ('BF16', (hidden, 8), encode('BF16', (hidden, 8), 0x3E80))
        for norm in ('norm_key', 'norm_query', 'norm_conv'):
            ple[f'{prefix}.{norm}.weight'] = ('BF16', (width,), encode('BF16', (width,), 0x3DCC))
        ple[f'{prefix}.conv1d.weight'] = ('BF16', (width, 1, 4), encode('BF16', (width, 1, 4), 0x3E00))
        embedding = f'{prefix}.ple_embedding'
        ple[f'{embedding}.layer_multipliers'] = ('I64', (3,), struct.pack('<3q', 1, 3, 5))
        ple[f'{embedding}.ngram_heads_vocab_sizes'] = ('I64', (4,), struct.pack('<4q', 5, 7, 11, 13))
        ple[f'{embedding}.ngram_heads_offsets'] = ('I64', (4,), struct.pack('<4q', 0, 5, 12, 23))
        ple[f'{embedding}.ngram_embedding.weight_scale'] = ('BF16', (1,), encode('BF16', (1,), 0x3F00))
        write_safetensors(root / 'ple.safetensors', ple)
        weight_map.update({name: 'ple.safetensors' for name in ple})
        for shard in range(2):
            name = f'{embedding}.ngram_embedding.shard_{shard}.weight'
            table = {name: ('F8_E4M3', (18, 2), bytes((shard * 36 + index) % 0x7E for index in range(36)))}
            write_safetensors(root / f'table-{shard}.safetensors', table)
            ple[name] = table[name]
            weight_map[name] = f'table-{shard}.safetensors'
    (root / 'model.safetensors.index.json').write_text(json.dumps({
        'metadata': {'total_size': 0},
        'weight_map': weight_map,
    }, sort_keys=True))
    return {**dense, **routed, **ple}


def add_layer(dense, routed, prefix, hidden, hc_count, lowrank, value_heads, value_head_dim,
              qkv_rows, z_rows, intermediate, shared_intermediate, experts):
    def add(suffix, shape, bits=0x3F80):
        dense[f'{prefix}.{suffix}'] = ('BF16', shape, encode('BF16', shape, bits))

    for branch in ('attn_hyper_connection', 'mlp_hyper_connection'):
        add(f'{branch}.hc_norm.weight', (hc_count * hidden,))
        add(f'{branch}.input_mix_weight_down.weight', (lowrank, hc_count * hidden))
        add(f'{branch}.block_inject_weight.weight', (hc_count, hc_count * hidden))
        add(f'{branch}.input_mix_weight_up.weight', (hc_count * hidden, lowrank))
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


def parse_package(data, host=None):
    header_end = data.index(b'end\n') + 4
    lines = data[:header_end].decode('ascii').splitlines()
    tensors = {}
    provenance = {}
    for line in lines:
        fields = line.split()
        if fields[0] == 'host_tensor' and host is not None:
            host[fields[1]] = {
                'dtype': fields[2], 'shape': fields[3], 'file': fields[5],
                'offset': int(fields[6]), 'byte_length': int(fields[7]), 'sha256': fields[8],
            }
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

    def test_layer_range_with_ple_keeps_the_table_outside_the_package(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / 'checkpoint'
            checkpoint.mkdir()
            sources = make_checkpoint(checkpoint, layers=(0, 1, 2), ple_layer=1)
            result = export_package((0, 2), checkpoint, root / 'range.qep')
            data = (root / 'range.qep').read_bytes()
            host = {}
            lines, tensors, provenance = parse_package(data, host)
            self.assertIn('shape gdn_decode 0-2 1 16 4', lines)
            self.assertIn('state ple_conv bf16 10240,9 dim-major', lines)
            self.assertIn('state ngram_context i64 2 row-major', lines)
            self.assertEqual(result['tensor_count'], 3 * 25 + 10)
            self.assertEqual(result['host_tensor_count'], 2)
            self.assertEqual(len(provenance), len(tensors) + len(host))
            for layer in range(3):
                self.assertIn(f'layers.{layer}.mlp.experts.w2_weight', tensors)
            prefix = 'model.language_model.layers.1.ple'
            kv = tensors['layers.1.ple.kv_proj.weight']
            self.assertEqual(kv['shape'], '48,8')
            self.assertEqual(
                payload(data, kv),
                sources[f'{prefix}.key_proj.weight'][2] + sources[f'{prefix}.value_proj.weight'][2],
            )
            self.assertEqual(tensors['layers.1.ple.conv1d.weight']['shape'], '32,4')
            self.assertNotIn('layers.0.ple.kv_proj.weight', tensors)
            eos = tensors['layers.1.ple.ple_embedding.eos_token_id']
            self.assertEqual(payload(data, eos), struct.pack('<q', 7))
            self.assertEqual(provenance['layers.1.ple.ple_embedding.eos_token_id'],
                             ('config-value', ['config.json:text_config.eos_token_id']))
            for shard in range(2):
                name = f'layers.1.ple.ple_embedding.ngram_embedding.shard_{shard}.weight'
                descriptor = host[name]
                self.assertEqual((descriptor['dtype'], descriptor['shape']), ('fp8e4m3', '18,2'))
                self.assertEqual(descriptor['file'], f'table-{shard}.safetensors')
                table = (checkpoint / descriptor['file']).read_bytes()
                stored = table[descriptor['offset']:descriptor['offset'] + descriptor['byte_length']]
                self.assertEqual(stored, sources[f'{prefix}.ple_embedding.ngram_embedding.shard_{shard}.weight'][2])
                self.assertEqual(descriptor['sha256'], hashlib.sha256(stored).hexdigest())
                self.assertEqual(provenance[name], ('host-copy', [f'{prefix}.ple_embedding.ngram_embedding.shard_{shard}.weight']))
                self.assertNotIn(name, tensors)
                self.assertIn(
                    f"checkpoint table-{shard}.safetensors {hashlib.sha256(table).hexdigest()}", lines
                )
            with self.assertRaisesRegex(ExportError, 'GDN'):
                export_package((2, 3), checkpoint, root / 'bad.qep')

    def test_output_cannot_be_written_into_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / 'checkpoint'
            checkpoint.mkdir()
            make_checkpoint(checkpoint)
            with self.assertRaisesRegex(ExportError, 'outside the read-only checkpoint'):
                export_package(0, checkpoint, checkpoint / 'bad.qep')


if __name__ == '__main__':
    unittest.main()
