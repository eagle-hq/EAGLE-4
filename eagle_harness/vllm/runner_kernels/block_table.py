# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM (Apache-2.0): the Triton kernels of vllm/v1/worker/gpu/block_table.py, rewritten in torch.
# Modified by Eagle AI Corp: torch operations on CPU tensors behind the argument list of each kernel.
# Notices and license texts: THIRD_PARTY_NOTICES.md and LICENSES/.
"""The block tables of a batch and its slot mappings."""

import torch

from eagle_harness.vllm.runner_kernels.utils import int32_pointer, rows


def _gather_block_tables_kernel(
    batch_idx_to_req_idx,
    src_block_table_ptrs,
    dst_block_table_ptrs,
    block_table_strides,
    num_blocks_ptr,
    num_blocks_stride,
    num_reqs,
    BLOCK_SIZE,
):
    for group in range(block_table_strides.numel()):
        stride = int(block_table_strides[group])
        src = int32_pointer(src_block_table_ptrs[group], num_blocks_stride * stride).view(-1, stride)
        # The runner owns full-capacity destinations, PCP allocates twice that capacity.
        capacity = max(num_reqs, num_blocks_stride)
        dst = int32_pointer(dst_block_table_ptrs[group], capacity * stride).view(-1, stride)
        counts = rows(num_blocks_ptr, num_blocks_stride)
        for batch in range(max(num_reqs, num_blocks_stride)):
            if batch >= num_reqs:
                dst[batch, :stride] = 0
                continue
            req = int(batch_idx_to_req_idx[batch])
            count = int(counts[group, req])
            dst[batch, :count].copy_(src[req, :count])


def _compute_slot_mappings_kernel(
    max_num_tokens,
    idx_mapping,
    query_start_loc,
    pos,
    block_table_ptrs,
    block_table_strides,
    block_sizes,
    slot_mapping_enabled,
    dcp_sharded,
    slot_mappings_ptr,
    slot_mappings_stride,
    cp_rank,
    CP_SIZE,
    CP_INTERLEAVE,
    PAD_ID,
    TRITON_BLOCK_SIZE,
):
    n = idx_mapping.shape[0]
    slots = rows(slot_mappings_ptr, slot_mappings_stride)
    for group in range(block_table_strides.numel()):
        stride = int(block_table_strides[group])
        num_rows = max(0, int(idx_mapping.max()) + 1) if n else 0
        table = int32_pointer(block_table_ptrs[group], num_rows * stride).view(num_rows, stride)
        size = int(block_sizes[group])
        enabled = bool(slot_mapping_enabled[group])
        slots[group, int(query_start_loc[n]) : max_num_tokens] = PAD_ID
        for batch in range(n):
            req = int(idx_mapping[batch])
            start, end = map(int, query_start_loc[batch : batch + 2])
            if req < 0 or not enabled:
                slots[group, start:end] = PAD_ID
                continue
            positions = pos[start:end].long()
            local = torch.ones_like(positions, dtype=torch.bool)
            if CP_SIZE != 1 and bool(dcp_sharded[group]):
                virtual_size = size * CP_SIZE
                offset = positions % virtual_size
                local = offset // CP_INTERLEAVE % CP_SIZE == cp_rank
                positions = (
                    positions // virtual_size * size
                    + offset // (CP_INTERLEAVE * CP_SIZE) * CP_INTERLEAVE
                    + offset % CP_INTERLEAVE
                )
            values = torch.full_like(positions, PAD_ID)
            values[local] = table[req, positions[local] // size] * size + positions[local] % size
            slots[group, start:end].copy_(values)
