# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM (Apache-2.0): the Triton kernels of vllm/v1/worker/gpu/model_states/mamba_hybrid.py and
# vllm/v1/worker/mamba_utils.py, rewritten in torch.
# Modified by Eagle AI Corp: torch operations on CPU tensors behind the argument list of each kernel.
# Notices and license texts: THIRD_PARTY_NOTICES.md and LICENSES/.
"""The state copies of Mamba layers around a step."""

import ctypes

from eagle_harness.vllm.runner_kernels.utils import int32_pointer


def _copy_state(
    req,
    source_col,
    destination_col,
    bias,
    block_tables,
    row_stride,
    bases,
    strides,
    elements,
    inner,
    widths,
    groups,
    dim_rows,
    dim_strides,
    dim_first,
):
    for state in range(bases.numel()):
        group = int(groups[state])
        table = int32_pointer(block_tables[group], (req + 1) * row_stride).view(-1, row_stride)
        width = int(widths[state])
        source = int(table[req, source_col if width else source_col + bias])
        destination = int(table[req, destination_col])
        base, stride, element = int(bases[state]), int(strides[state]), int(elements[state])
        src, dst = base + source * stride, base + destination * stride
        if width and bias >= width:
            continue
        if width and dim_first:
            for row in range(int(dim_rows[state])):
                offset = row * int(dim_strides[state])
                ctypes.memmove(dst + offset, src + offset + bias * element, (width - bias) * element)
        elif width:
            token_bytes = int(inner[state]) * element
            ctypes.memmove(dst, src + bias * token_bytes, (width - bias) * token_bytes)
        else:
            ctypes.memmove(dst, src, int(inner[state]) * element)


def preprocess_mamba_align_fused_kernel(
    idx_mapping_ptr,
    state_idx_ptr,
    num_computed_tokens_ptr,
    query_start_loc_ptr,
    num_accepted_tokens_ptr,
    src_col_ptr,
    src_off_ptr,
    num_reqs,
    BLOCK_SIZE,
    MAMBA_BLOCK_SIZE,
):
    requests = idx_mapping_ptr[:num_reqs].long()
    previous = state_idx_ptr[requests].clone()
    src_col_ptr[requests] = previous
    src_off_ptr[requests] = (num_accepted_tokens_ptr[requests] - 1).clamp_min(0)
    computed = (
        num_computed_tokens_ptr[requests] + query_start_loc_ptr[1 : num_reqs + 1] - query_start_loc_ptr[:num_reqs]
    )
    current = (computed + MAMBA_BLOCK_SIZE - 1) // MAMBA_BLOCK_SIZE - 1
    state_idx_ptr[requests] = current
    num_accepted_tokens_ptr[requests[(previous >= 0) & (previous != current)]] = 1


def precopy_mamba_align_fused_kernel(
    mamba_state_idx_ptr,
    src_col_ptr,
    token_bias_ptr,
    block_table_ptrs_ptr,
    block_table_stride_req,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_elem_sizes_ptr,
    state_inner_sizes_ptr,
    state_conv_widths_ptr,
    state_group_indices_ptr,
    state_dim_row_count_ptr,
    state_dim_row_stride_ptr,
    idx_mapping_ptr,
    num_reqs,
    COPY_BLOCK_SIZE,
    CONV_STATE_DIM_FIRST,
    HAS_IDX_MAPPING=True,
    TEMPORAL_TILES=1,
):
    for batch in range(num_reqs):
        req = int(idx_mapping_ptr[batch]) if HAS_IDX_MAPPING else batch
        if req < 0:
            continue
        source = int(src_col_ptr[req])
        destination = int(mamba_state_idx_ptr[req])
        if source < 0 or source == destination:
            continue
        bias = int(token_bias_ptr[req])
        _copy_state(
            req,
            source,
            destination,
            bias,
            block_table_ptrs_ptr,
            block_table_stride_req,
            state_base_addrs_ptr,
            state_block_strides_ptr,
            state_elem_sizes_ptr,
            state_inner_sizes_ptr,
            state_conv_widths_ptr,
            state_group_indices_ptr,
            state_dim_row_count_ptr,
            state_dim_row_stride_ptr,
            CONV_STATE_DIM_FIRST,
        )


def postprocess_mamba_fused_kernel(
    num_accepted_tokens_ptr,
    mamba_state_idx_ptr,
    num_scheduled_tokens_ptr,
    num_computed_tokens_ptr,
    num_draft_tokens_ptr,
    block_table_ptrs_ptr,
    block_table_stride_req,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_elem_sizes_ptr,
    state_inner_sizes_ptr,
    state_conv_widths_ptr,
    state_group_indices_ptr,
    state_dim_row_count_ptr,
    state_dim_row_stride_ptr,
    num_accepted_tokens_out_ptr,
    idx_mapping_ptr,
    num_reqs,
    block_size,
    COPY_BLOCK_SIZE,
    CONV_STATE_DIM_FIRST,
    HAS_IDX_MAPPING=False,
    PRECOMPUTED_NEW_COMPUTED=False,
    TEMPORAL_TILES=1,
):
    for batch in range(num_reqs):
        req = int(idx_mapping_ptr[batch]) if HAS_IDX_MAPPING else batch
        if req < 0:
            continue
        accepted = int(num_accepted_tokens_ptr[req])
        source = int(mamba_state_idx_ptr[req])
        if PRECOMPUTED_NEW_COMPUTED:
            computed = int(num_computed_tokens_ptr[req])
            running = computed - accepted + 1
        else:
            running = int(num_computed_tokens_ptr[req] + num_scheduled_tokens_ptr[req] - num_draft_tokens_ptr[req])
            computed = running + accepted - 1
        aligned = computed // block_size * block_size
        if aligned < running:
            continue
        bias = aligned - running
        destination = aligned // block_size - 1
        if source == destination:
            num_accepted_tokens_out_ptr[req] = 1
            if bias == 0:
                continue
        _copy_state(
            req,
            source,
            destination,
            bias,
            block_table_ptrs_ptr,
            block_table_stride_req,
            state_base_addrs_ptr,
            state_block_strides_ptr,
            state_elem_sizes_ptr,
            state_inner_sizes_ptr,
            state_conv_widths_ptr,
            state_group_indices_ptr,
            state_dim_row_count_ptr,
            state_dim_row_stride_ptr,
            CONV_STATE_DIM_FIRST,
        )
