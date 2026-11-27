import triton
import triton.language as tl


@triton.jit
def gdn_unpack_qkv_kernel(
    conv_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    KEY_DIM: tl.constexpr,
    VALUE_DIM: tl.constexpr,
    CONV_DIM: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    token = tl.program_id(0)
    chunk = tl.program_id(1)
    offs = tl.arange(0, HEAD_DIM)
    key_chunks: tl.constexpr = KEY_DIM // HEAD_DIM
    if chunk < key_chunks:
        tl.store(q_ptr + token * KEY_DIM + chunk * HEAD_DIM + offs,
                 tl.load(conv_ptr + token * CONV_DIM + chunk * HEAD_DIM + offs))
    elif chunk < 2 * key_chunks:
        source_chunk = chunk
        output_chunk = chunk - key_chunks
        tl.store(k_ptr + token * KEY_DIM + output_chunk * HEAD_DIM + offs,
                 tl.load(conv_ptr + token * CONV_DIM + source_chunk * HEAD_DIM + offs))
    else:
        source_chunk = chunk
        output_chunk = chunk - 2 * key_chunks
        tl.store(v_ptr + token * VALUE_DIM + output_chunk * HEAD_DIM + offs,
                 tl.load(conv_ptr + token * CONV_DIM + source_chunk * HEAD_DIM + offs))


@triton.jit
def gdn_conv_history_kernel(
    qkv_ptr,
    conv_state_ptr,
    state_indices_ptr,
    token_request_ptr,
    query_start_ptr,
    snapshot_ptr,
    CONV_DIM: tl.constexpr,
    CONV_STATE_STRIDE: tl.constexpr,
    QKVZ_STRIDE: tl.constexpr,
    SNAPSHOT_TOKENS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    token = tl.program_id(0)
    channel = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = channel < CONV_DIM
    request = tl.load(token_request_ptr + token)
    bos = tl.load(query_start_ptr + request)
    state = tl.load(state_indices_ptr + request)
    for column in tl.static_range(3):
        # Post-token window: the two inputs before this token plus the token itself.
        local = token - bos + column - 2
        initial = tl.load(
            conv_state_ptr
            + state * CONV_DIM * CONV_STATE_STRIDE
            + channel * CONV_STATE_STRIDE
            + local
            + 3,
            mask=mask & (local < 0),
            other=0.0,
        )
        projected = tl.load(
            qkv_ptr + (bos + local) * QKVZ_STRIDE + channel,
            mask=mask & (local >= 0),
            other=0.0,
        )
        # Snapshot rows are per (slot, token) like the recurrent state, so commit can restore any
        # request's accepted row after other requests have stepped; slot = state index - 1.
        tl.store(
            snapshot_ptr + ((state - 1) * SNAPSHOT_TOKENS + token - bos) * CONV_DIM * 3 + channel * 3 + column,
            tl.where(local < 0, initial, projected),
            mask=mask,
        )


@triton.jit
def gdn_gated_rms_norm_kernel(
    core_ptr,
    z_ptr,
    weight_ptr,
    out_ptr,
    eps,
    NUM_VALUE_HEADS: tl.constexpr,
    VALUE_DIM: tl.constexpr,
    QKVZ_STRIDE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    offs = tl.arange(0, HEAD_DIM)
    core = tl.load(core_ptr + (token * NUM_VALUE_HEADS + head) * HEAD_DIM + offs).to(tl.float32)
    z = tl.load(z_ptr + token * QKVZ_STRIDE + head * HEAD_DIM + offs).to(tl.float32)
    weight = tl.load(weight_ptr + offs).to(tl.float32)
    normalized = core * tl.rsqrt(tl.sum(core * core, axis=0) / HEAD_DIM + eps) * weight
    result = normalized * tl.sigmoid(z)
    tl.store(out_ptr + token * VALUE_DIM + head * HEAD_DIM + offs, result.to(tl.bfloat16))


@triton.jit
def gdn_restore_conv_kernel(
    snapshot_ptr,
    conv_state_ptr,
    slots: tl.uint64,
    accepted: tl.uint64,
    CONV_DIM: tl.constexpr,
    CONV_STATE_STRIDE: tl.constexpr,
    SNAPSHOT_TOKENS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Request i's slot and accepted snapshot row are nibble i of the two scalars, so a commit
    # uploads no index buffer.
    shift = (4 * tl.program_id(0)).to(tl.uint64)
    slot = (slots >> shift).to(tl.int64) & 15
    row = slot * SNAPSHOT_TOKENS + ((accepted >> shift).to(tl.int64) & 15)
    channel = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = channel < CONV_DIM
    for column in tl.static_range(3):
        tl.store(
            conv_state_ptr + (slot + 1) * CONV_DIM * CONV_STATE_STRIDE + channel * CONV_STATE_STRIDE + column,
            tl.load(snapshot_ptr + row * CONV_DIM * 3 + channel * 3 + column, mask=mask),
            mask=mask,
        )


@triton.jit
def qsa_ring_snapshot_kernel(
    qkv_ptr,
    token_request_ptr,
    query_start_ptr,
    request_slot_ptr,
    snapshot_ptr,
    QKV_STRIDE: tl.constexpr,
    K_OFFSET: tl.constexpr,
    D: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
):
    # Wave Q27: Per-(slot, local_token) snapshot of raw QSA indexer keys for extended
    # decode steps (> 5 tokens per request), avoiding RING=8 in-step/rollback aliasing.
    token = tl.program_id(0).to(tl.int64)
    dims = tl.arange(0, D)
    request = tl.load(token_request_ptr + token)
    start = tl.load(query_start_ptr + request).to(tl.int64)
    slot = tl.load(request_slot_ptr + request).to(tl.int64)
    local = token - start
    if local < MAX_TOKENS:
        val = tl.load(qkv_ptr + token * QKV_STRIDE + K_OFFSET + dims)
        tl.store(snapshot_ptr + (slot * MAX_TOKENS + local) * D + dims, val)
