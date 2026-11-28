import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from export_package import ExportError, export_package, quantize_nvfp4
from reference_layer0 import dequantize_nvfp4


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


def make_checkpoint(root, layers=(0,), ple_layer=None, head=False, mtp=False):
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
    qsa = 3 in layers
    if ple_layer is not None or qsa:
        config['text_config']['layer_types'] = ['linear_attention'] * 3 + ['full_attention']
    if qsa:
        config['text_config'].update({
            'num_attention_heads': 2,
            'num_key_value_heads': 1,
            'head_dim': 4,
            'indexer_n_heads': 1,
            'indexer_kv_heads': 1,
            'indexer_head_dim': 4,
        })
    if ple_layer is not None:
        config['text_config'].update({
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
                  value_heads, value_head_dim, qkv_rows, z_rows, intermediate, shared_intermediate, experts,
                  qsa=layer == 3)
    if head:
        config['text_config']['vocab_size'] = 32
        config['text_config']['num_hidden_layers'] = max(layers) + 1
        width = hc_count * hidden
        mixer = 'model.language_model.hyper_connection_mixer'
        dense[f'{mixer}.hc_norm.weight'] = ('BF16', (width,), encode('BF16', (width,), 0x3C00))
        dense[f'{mixer}.input_mix_weight_down.weight'] = ('BF16', (lowrank, width), encode('BF16', (lowrank, width), 0x3C40))
        dense[f'{mixer}.input_mix_weight_up.weight'] = ('BF16', (width, lowrank), encode('BF16', (width, lowrank), 0x3C80))
        dense['lm_head.weight'] = ('BF16', (32, hidden), encode('BF16', (32, hidden), 0x3CC0))
        (root / 'config.json').write_text(json.dumps(config, sort_keys=True))
    if mtp:
        dense['mtp.fc_hidden.weight'] = ('BF16', (hidden, hidden), encode('BF16', (hidden, hidden), 0x3D00))
        dense['mtp.layers.0.mlp.gate.weight'] = ('BF16', (experts, hidden), encode('BF16', (experts, hidden), 0x3D40))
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
              qkv_rows, z_rows, intermediate, shared_intermediate, experts, qsa=False):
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


def make_mtp_checkpoint(root):
    """A 48-layer config with only the MTP tensors the drafter package reads."""
    hidden, hc_count, lowrank = 16, 2, 3
    intermediate, shared_intermediate, experts = 16, 8, 2
    width = hc_count * hidden
    config = {
        'model_type': 'qwen4_exp',
        'quantization_config': {'config_groups': {'group_0': {'weights': {'group_size': 16}}}},
        'text_config': {
            'hidden_size': hidden,
            'hc_count': hc_count,
            'hc_lowrank': lowrank,
            'linear_num_key_heads': 1,
            'linear_key_head_dim': 4,
            'linear_num_value_heads': 2,
            'linear_value_head_dim': 4,
            'linear_conv_kernel_dim': 4,
            'moe_intermediate_size': intermediate,
            'shared_expert_intermediate_size': shared_intermediate,
            'num_experts': experts,
            'vocab_size': 32,
            'num_attention_heads': 2,
            'num_key_value_heads': 1,
            'head_dim': 4,
            'indexer_n_heads': 1,
            'indexer_kv_heads': 1,
            'indexer_head_dim': 4,
            'layer_types': (['linear_attention'] * 3 + ['full_attention']) * 12,
            'mtp': {'layer_types': ['full_attention']},
        },
    }
    (root / 'config.json').write_text(json.dumps(config, sort_keys=True))
    dense, routed = {}, {}
    add_layer(dense, routed, 'mtp.layers.0', hidden, hc_count, lowrank, 2, 4, 16, 8,
              intermediate, shared_intermediate, experts, qsa=True)
    # The checkpoint carries BF16 stacked experts, not per-expert NVFP4.
    routed.clear()
    one = 0x3F80  # BF16 1.0
    dense['mtp.layers.0.mlp.experts.gate_up_proj'] = (
        'BF16', (experts, 2 * intermediate, hidden),
        encode('BF16', (experts, 2 * intermediate, hidden), one),
    )
    dense['mtp.layers.0.mlp.experts.down_proj'] = (
        'BF16', (experts, hidden, intermediate),
        encode('BF16', (experts, hidden, intermediate), one),
    )
    mixer = 'mtp.hyper_connection_mixer'
    dense[f'{mixer}.hc_norm.weight'] = ('BF16', (width,), encode('BF16', (width,), 0x3C00))
    dense[f'{mixer}.input_mix_weight_down.weight'] = ('BF16', (lowrank, width), encode('BF16', (lowrank, width), 0x3C40))
    dense[f'{mixer}.input_mix_weight_up.weight'] = ('BF16', (width, lowrank), encode('BF16', (width, lowrank), 0x3C80))
    dense['lm_head.weight'] = ('BF16', (32, hidden), encode('BF16', (32, hidden), 0x3CC0))
    dense['model.language_model.embed_tokens.weight'] = ('BF16', (32, hidden), encode('BF16', (32, hidden), 0x3D00))
    dense['mtp.fc_embedding.weight'] = ('BF16', (hidden, hidden), encode('BF16', (hidden, hidden), 0x3D40))
    dense['mtp.fc_hidden.weight'] = ('BF16', (hidden, hidden), encode('BF16', (hidden, hidden), 0x3D80))
    dense['mtp.pre_fc_norm_embedding.weight'] = ('BF16', (hidden,), encode('BF16', (hidden,), 0x3DC0))
    dense['mtp.pre_fc_norm_hidden.weight'] = ('BF16', (width,), encode('BF16', (width,), 0x3E00))
    write_safetensors(root / 'dense.safetensors', dense)
    write_safetensors(root / 'experts.safetensors', routed)
    (root / 'model.safetensors.index.json').write_text(json.dumps({
        'metadata': {'total_size': 0},
        'weight_map': {name: 'dense.safetensors' for name in dense},
    }, sort_keys=True))
    return dense


def parse_package(data, host=None, device=None):
    header_end = data.index(b'end\n') + 4
    lines = data[:header_end].decode('ascii').splitlines()
    tensors = {}
    provenance = {}
    for line in lines:
        fields = line.split()
        if fields[0] == 'host_tensor' and host is not None:
            host[fields[1]] = {
                'dtype': fields[2], 'shape': fields[3], 'layout': fields[4], 'file': fields[5],
                'offset': int(fields[6]), 'byte_length': int(fields[7]), 'sha256': fields[8],
            }
        if fields[0] == 'device_tensor' and device is not None:
            device[fields[1]] = {
                'dtype': fields[2], 'shape': fields[3], 'layout': fields[4],
                'range_count': int(fields[5]), 'zero_tail': int(fields[6]), 'ranges': [],
            }
        if fields[0] == 'device_range' and device is not None:
            device[fields[1]]['ranges'].append({
                'file': fields[2], 'offset': int(fields[3]),
                'byte_length': int(fields[4]), 'sha256': fields[5],
            })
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

    def test_reference_weights_match_embedded_upload_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / 'checkpoint'
            checkpoint.mkdir()
            make_checkpoint(checkpoint)
            export_package(0, checkpoint, root / 'embedded.qep')
            result = export_package(0, checkpoint, root / 'reference.qep', reference_weights=True)
            embedded_data = (root / 'embedded.qep').read_bytes()
            reference_data = (root / 'reference.qep').read_bytes()
            _, embedded, _ = parse_package(embedded_data)
            device = {}
            _, referenced, provenance = parse_package(reference_data, device=device)
            self.assertEqual(result['device_reference_count'], 22)
            self.assertEqual(len(device), 22)
            self.assertEqual(len(referenced), 3)
            self.assertEqual(
                set(referenced),
                {
                    'layers.0.linear_attn.in_proj_qkvz.sm80_w8a16_q',
                    'layers.0.linear_attn.in_proj_qkvz.sm80_w8a16_scale',
                    'layers.0.linear_attn.A_log',
                },
            )
            self.assertLess(len(reference_data), len(embedded_data))
            for name, descriptor in device.items():
                stored = b''.join(
                    (checkpoint / range_['file']).read_bytes()[
                        range_['offset']:range_['offset'] + range_['byte_length']
                    ]
                    for range_ in descriptor['ranges']
                ) + bytes(descriptor['zero_tail'])
                original = embedded[name]
                self.assertEqual(stored, payload(embedded_data, original), name)
                self.assertEqual(descriptor['range_count'], len(descriptor['ranges']), name)
                self.assertEqual(descriptor['dtype'], original['dtype'], name)
                self.assertEqual(descriptor['shape'], original['shape'], name)
                self.assertEqual(descriptor['layout'], original['layout'], name)
                self.assertEqual(provenance[name][0], 'host-copy')
            for name, descriptor in referenced.items():
                self.assertEqual(
                    payload(reference_data, descriptor), payload(embedded_data, embedded[name]), name,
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

    def test_embedding_is_a_host_tensor_of_the_checkpoint_shard(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / 'checkpoint'
            checkpoint.mkdir()
            make_checkpoint(checkpoint, layers=(0,))
            config = json.loads((checkpoint / 'config.json').read_text())
            config['text_config']['vocab_size'] = 5
            (checkpoint / 'config.json').write_text(json.dumps(config, sort_keys=True))
            name = 'model.language_model.embed_tokens.weight'
            rows = bytes(range(5 * 16 * 2))
            write_safetensors(checkpoint / 'embed.safetensors', {
                'lm_head.weight': ('BF16', (2,), b'\x00' * 4),
                name: ('BF16', (5, 16), rows),
            })
            index = json.loads((checkpoint / 'model.safetensors.index.json').read_text())
            index['weight_map'][name] = 'embed.safetensors'
            (checkpoint / 'model.safetensors.index.json').write_text(json.dumps(index))
            with self.assertRaises(ExportError):
                export_package(1, checkpoint, root / 'bad.qep', embedding=True)
            result = export_package(0, checkpoint, root / 'rank0.qep', embedding=True)
            data = (root / 'rank0.qep').read_bytes()
            host = {}
            lines, tensors, provenance = parse_package(data, host)
            self.assertEqual(result['host_tensor_count'], 1)
            self.assertNotIn('embed_tokens.weight', tensors)
            descriptor = host['embed_tokens.weight']
            self.assertEqual((descriptor['dtype'], descriptor['shape'], descriptor['file']),
                             ('bf16', '5,16', 'embed.safetensors'))
            shard = (checkpoint / 'embed.safetensors').read_bytes()
            stored = shard[descriptor['offset']:descriptor['offset'] + descriptor['byte_length']]
            self.assertEqual(stored, rows)
            self.assertEqual(descriptor['sha256'], hashlib.sha256(stored).hexdigest())
            self.assertEqual(provenance['embed_tokens.weight'], ('host-copy', [name]))
            self.assertIn(f"checkpoint embed.safetensors {hashlib.sha256(shard).hexdigest()}", lines)
            self.assertFalse(any(line.startswith('state ple_conv') for line in lines))

    def test_qsa_layer_exports_attention_indexer_and_cache_states(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / 'checkpoint'
            checkpoint.mkdir()
            sources = make_checkpoint(checkpoint, layers=(3,))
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

    def test_qsa_layer_reference_weights_exports_all_external_and_matches_embedded(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / 'checkpoint'
            checkpoint.mkdir()
            make_checkpoint(checkpoint, layers=(3,))
            embedded_path = root / 'layer3_embedded.qep'
            reference_path = root / 'layer3_reference.qep'
            embedded_result = export_package(3, checkpoint, embedded_path, reference_weights=False)
            reference_result = export_package(3, checkpoint, reference_path, reference_weights=True)
            embedded_data = embedded_path.read_bytes()
            reference_data = reference_path.read_bytes()
            _, embedded, _ = parse_package(embedded_data)
            device = {}
            lines, referenced, provenance = parse_package(reference_data, device=device)

            self.assertEqual(embedded_result['tensor_count'], 22)
            self.assertEqual(reference_result['tensor_count'], 0)
            self.assertEqual(reference_result['device_reference_count'], 22)
            self.assertEqual(reference_result['file_bytes'], len(reference_data))
            self.assertIn('tensor_count 0', lines)
            self.assertIn('shape qsa_decode 3 1 16 4', lines)
            self.assertEqual(len(referenced), 0)
            self.assertEqual(len(device), 22)
            self.assertEqual(len(provenance), 22)
            for name, descriptor in device.items():
                stored = b''.join(
                    (checkpoint / range_['file']).read_bytes()[
                        range_['offset']:range_['offset'] + range_['byte_length']
                    ]
                    for range_ in descriptor['ranges']
                ) + bytes(descriptor['zero_tail'])
                original = embedded[name]
                self.assertEqual(stored, payload(embedded_data, original), name)
                self.assertEqual(descriptor['dtype'], original['dtype'], name)
                self.assertEqual(descriptor['shape'], original['shape'], name)
                self.assertEqual(descriptor['layout'], original['layout'], name)
                self.assertEqual(provenance[name][0], 'host-copy', name)

    def test_hybrid_range_unions_gdn_and_qsa_records(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / 'checkpoint'
            checkpoint.mkdir()
            make_checkpoint(checkpoint, layers=(0, 1, 2, 3), ple_layer=1)
            result = export_package((0, 3), checkpoint, root / 'hybrid.qep')
            lines, tensors, _ = parse_package((root / 'hybrid.qep').read_bytes())
            self.assertEqual(result['tensor_count'], 3 * 25 + 10 + 22)
            self.assertIn('shape hybrid_decode 0-3 1 16 4', lines)
            for record in ('state gdn_conv bf16 10240,7 dim-major', 'state qsa_key bf16 262144,2,256 qsa-paged-v1',
                           'state ple_conv bf16 10240,9 dim-major', 'tolerance gdn_recurrent 0.0001 0.0001',
                           'tolerance qsa_attention 0.02 0.02'):
                self.assertIn(record, lines)
            for name in ('state hc_streams', 'state position', 'tolerance layer_output'):
                self.assertEqual(sum(line.startswith(name + ' ') for line in lines), 1, name)
            for kernel in ('w8a16-sm80', 'qsa-sm80', 'nvfp4-moe'):
                self.assertTrue(any(line.startswith(f'kernel {kernel} ') for line in lines), kernel)
            self.assertIn('layers.3.self_attn.qkv_index_proj.weight', tensors)
            self.assertIn('layers.2.linear_attn.out_proj.weight', tensors)


    def test_head_and_mtp_sections_round_trip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / 'checkpoint'
            checkpoint.mkdir()
            sources = make_checkpoint(checkpoint, head=True, mtp=True)
            output = root / 'rank1.qep'
            result = export_package(0, checkpoint, output, head=True, mtp=True)
            data = output.read_bytes()
            _, tensors, _ = parse_package(data)
            self.assertEqual(result['tensor_count'], 25 + 4 + 2)
            for name, source_name in (
                ('hyper_connection_mixer.hc_norm.weight', 'model.language_model.hyper_connection_mixer.hc_norm.weight'),
                ('hyper_connection_mixer.input_mix_weight_down.weight', 'model.language_model.hyper_connection_mixer.input_mix_weight_down.weight'),
                ('hyper_connection_mixer.input_mix_weight_up.weight', 'model.language_model.hyper_connection_mixer.input_mix_weight_up.weight'),
                ('lm_head.weight', 'lm_head.weight'),
                ('mtp.fc_hidden.weight', 'mtp.fc_hidden.weight'),
                ('mtp.layers.0.mlp.gate.weight', 'mtp.layers.0.mlp.gate.weight'),
            ):
                self.assertIn(name, tensors)
                self.assertEqual(payload(data, tensors[name]), sources[source_name][2])
            plain = root / 'plain.qep'
            export_package(0, checkpoint, plain)
            _, plain_tensors, _ = parse_package(plain.read_bytes())
            self.assertNotIn('lm_head.weight', plain_tensors)
            self.assertFalse(any(name.startswith('mtp.') for name in plain_tensors))

    def test_head_requires_last_model_layer(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / 'checkpoint'
            checkpoint.mkdir()
            make_checkpoint(checkpoint, layers=(0, 1), head=True)
            with self.assertRaisesRegex(ExportError, 'last model layer'):
                export_package(0, checkpoint, root / 'bad.qep', head=True)

    def test_nvfp4_quantizer_round_trips_through_reference_dequant(self):
        rng = np.random.default_rng(7)
        weights = (rng.standard_normal((8, 64)) * np.array([3.0, 1.0, 0.1, 5.0, 2.0, 1.0, 1.0, 0.5])[:, None]).astype(np.float32)
        packed, scales, global_scale = quantize_nvfp4(weights)
        self.assertEqual(packed.shape, (8, 32))
        self.assertEqual(scales.shape, (8, 4))
        restored = dequantize_nvfp4(packed, scales, float(global_scale))
        # FP4 has ~2 mantissa bits; per-group relative error stays bounded.
        for row in range(8):
            for group in range(4):
                original = weights[row, group * 16:(group + 1) * 16]
                error = np.abs(restored[row, group * 16:(group + 1) * 16] - original)
                self.assertLessEqual(error.max(), 0.30 * np.abs(original).max() + 1e-6)
        zeros = np.zeros((2, 16), dtype=np.float32)
        packed, scales, global_scale = quantize_nvfp4(zeros)
        self.assertTrue(np.all(dequantize_nvfp4(packed, scales, float(global_scale)) == 0))

    def test_mtp_package_exports_layer_48_with_quantized_experts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / 'checkpoint'
            checkpoint.mkdir()
            make_mtp_checkpoint(checkpoint)
            output = root / 'mtp.qep'
            export_package(48, checkpoint, output, mtp_package=True)
            data = output.read_bytes()
            host = {}
            lines, tensors, provenance = parse_package(data, host=host)
            self.assertIn('shape hybrid_decode 48 1 16 4', lines)
            for name in (
                'layers.48.self_attn.qkv_index_proj.weight',
                'layers.48.mlp.experts.w13_weight',
                'layers.48.mlp.experts.w2_weight_scale_2',
                'hyper_connection_mixer.hc_norm.weight',
            ):
                self.assertIn(name, tensors)
            # No lm_head: the drafter shares rank 1's buffer (docs/mtp.md).
            self.assertNotIn('lm_head.weight', tensors)
            self.assertEqual(
                provenance['layers.48.mlp.experts.w13_weight'][0], 'bf16-to-nvfp4'
            )
            # FCs are device tensors (executor GEMMs); norms/embedding host.
            for name in ('mtp.fc_embedding.weight', 'mtp.fc_hidden.weight'):
                self.assertIn(name, tensors)
            for name in (
                'embed_tokens.weight',
                'mtp.pre_fc_norm_embedding.weight',
                'mtp.pre_fc_norm_hidden.weight',
            ):
                self.assertIn(name, host)
            # Expert weights are constant 1.0 in the synthetic checkpoint;
            # the quantized package must dequantize back to ~1.0.
            descriptor = tensors['layers.48.mlp.experts.w13_weight']
            packed = np.frombuffer(payload(data, descriptor), dtype=np.uint8).reshape(2, 32, 8)
            scales = np.frombuffer(
                payload(data, tensors['layers.48.mlp.experts.w13_weight_scale']), dtype=np.uint8
            ).reshape(2, 32, 1)
            globals_ = np.frombuffer(
                payload(data, tensors['layers.48.mlp.experts.w13_weight_scale_2']), dtype='<f4'
            ).reshape(2, 2)
            for expert in range(2):
                for half in range(2):
                    rows = slice(half * 16, (half + 1) * 16)
                    restored = dequantize_nvfp4(
                        packed[expert, rows], scales[expert, rows], float(globals_[expert, half])
                    )
                    self.assertTrue(np.all(np.abs(restored - 1.0) < 0.05))
            with self.assertRaisesRegex(ExportError, 'takes no'):
                export_package(48, checkpoint, root / 'bad.qep', mtp_package=True, head=True)

    def test_quantized_experts_shares_one_global_scale_for_gate_and_up(self):
        # Asymmetric gate vs up magnitudes (ratio ~3.57x, matching mtp.ref.qep's
        # original divergence) must share one global scale across both halves so
        # scale_2[:, 0] == scale_2[:, 1] while reconstructing both halves cleanly.
        rng = np.random.default_rng(20261127)
        experts, intermediate, hidden = 2, 16, 32
        gate_up = np.empty((experts, 2 * intermediate, hidden), dtype=np.float32)
        gate_up[0, :intermediate] = rng.standard_normal((intermediate, hidden)) * 0.3665
        gate_up[0, intermediate:] = rng.standard_normal((intermediate, hidden)) * 1.0
        gate_up[1, :intermediate] = rng.standard_normal((intermediate, hidden)) * 3.5657
        gate_up[1, intermediate:] = rng.standard_normal((intermediate, hidden)) * 1.0
        down = rng.standard_normal((experts, hidden, intermediate)).astype(np.float32)

        def to_bf16_bytes(array):
            bits = array.astype(np.float32).view(np.uint32)
            bf16 = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype('<u2')
            return bf16.tobytes(), (bf16.astype(np.uint32) << 16).view(np.float32)

        gate_up_bytes, gate_up_bf16 = to_bf16_bytes(gate_up)
        down_bytes, _ = to_bf16_bytes(down)

        class FakeSource:
            def __init__(self, shape, raw):
                self.shape = shape
                self._raw = raw

            def read(self):
                return self._raw

        from tools.export_package import _quantized_experts

        tensors = {
            t.name: t
            for t in _quantized_experts(
                'layers.48',
                FakeSource(gate_up.shape, gate_up_bytes),
                FakeSource(down.shape, down_bytes),
                experts,
                intermediate,
                hidden,
                16,
            )
        }
        packed = np.frombuffer(
            b''.join(tensors['layers.48.mlp.experts.w13_weight'].chunker()), dtype=np.uint8
        ).reshape(experts, 2 * intermediate, hidden // 2)
        scales = np.frombuffer(
            b''.join(tensors['layers.48.mlp.experts.w13_weight_scale'].chunker()), dtype=np.uint8
        ).reshape(experts, 2 * intermediate, hidden // 16)
        globals_ = np.frombuffer(
            b''.join(tensors['layers.48.mlp.experts.w13_weight_scale_2'].chunker()), dtype='<f4'
        ).reshape(experts, 2)
        self.assertTrue(np.array_equal(globals_[:, 0], globals_[:, 1]))
        for expert in range(experts):
            restored = dequantize_nvfp4(packed[expert], scales[expert], float(globals_[expert, 0]))
            for row in range(2 * intermediate):
                for group in range(hidden // 16):
                    orig = gate_up_bf16[expert, row, group * 16 : (group + 1) * 16]
                    err = np.abs(restored[row, group * 16 : (group + 1) * 16] - orig)
                    self.assertLessEqual(err.max(), 0.30 * np.abs(orig).max() + 1e-5)

    def test_output_cannot_be_written_into_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / 'checkpoint'
            checkpoint.mkdir()
            make_checkpoint(checkpoint)
            with self.assertRaisesRegex(ExportError, 'outside the read-only checkpoint'):
                export_package(0, checkpoint, checkpoint / 'bad.qep')


if __name__ == '__main__':
    unittest.main()
