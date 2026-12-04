# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM (Apache-2.0): the Triton kernels of vllm/v1/worker/gpu/sample/batch_shard.py, rewritten in torch.
# Modified by Eagle AI Corp: torch operations on CPU tensors behind the argument list of each kernel.
# Notices and license texts: THIRD_PARTY_NOTICES.md and LICENSES/.
"""The plan of the sampler's batch shards and the packing of their outputs."""

import torch

from eagle_harness.vllm.runner_kernels.utils import rows


def _build_shard_plan_kernel(
    idx_mapping_ptr,
    cu_num_logits_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    sorted_logits_indices_ptr,
    gathered_src_indices_ptr,
    local_idx_mapping_ptr,
    local_cu_num_logits_ptr,
    local_logits_indices_ptr,
    local_expanded_idx_mapping_ptr,
    local_expanded_local_pos_ptr,
    local_seq_lens_ptr,
    num_reqs,
    local_logits_start,
    max_num_reqs_per_rank,
    TP_SIZE,
    TP_RANK,
    PADDED_NUM_REQS,
    PADDED_NUM_LOGITS_PER_REQ,
    *,
    num_warps=1,
):
    owners = idx_mapping_ptr[:num_reqs].long() % TP_SIZE
    lengths = cu_num_logits_ptr[1 : num_reqs + 1] - cu_num_logits_ptr[:num_reqs]
    local_cu_num_logits_ptr[0] = 0
    for row in range(num_reqs):
        owner = int(owners[row])
        earlier = (owners == owner) & (torch.arange(num_reqs) < row)
        start = int(lengths[owners < owner].sum() + lengths[earlier].sum())
        count = int(lengths[row])
        query_start = int(query_start_loc_ptr[row + 1]) - count
        indices = torch.arange(query_start, query_start + count)
        sorted_logits_indices_ptr[start : start + count] = indices
        local_row = int(earlier.sum())
        gathered_src_indices_ptr[row] = owner * max_num_reqs_per_rank + local_row
        if owner == TP_RANK:
            local_start = start - local_logits_start
            req = idx_mapping_ptr[row]
            local_idx_mapping_ptr[local_row] = req
            local_cu_num_logits_ptr[local_row + 1] = local_start + count
            local_logits_indices_ptr[local_start : local_start + count] = indices
            local_expanded_idx_mapping_ptr[local_start : local_start + count] = req
            local_expanded_local_pos_ptr[local_start : local_start + count] = torch.arange(count)
            local_seq_lens_ptr[local_row] = seq_lens_ptr[row]


def _pack_sampler_output_kernel(
    packed_ptr,
    packed_stride,
    sampled_token_ids_ptr,
    sampled_token_ids_stride,
    num_sampled_ptr,
    num_rejected_ptr,
    num_nans_ptr,
    local_cu_num_logits_ptr,
    max_num_logits_per_req,
    num_src_cols,
    BLOCK_SIZE,
):
    packed = rows(packed_ptr, packed_stride)
    sampled = rows(sampled_token_ids_ptr, sampled_token_ids_stride)
    for row in range(num_sampled_ptr.shape[0]):
        packed[row, :max_num_logits_per_req] = 0
        count = min(num_src_cols, max_num_logits_per_req)
        packed[row, :count] = sampled[row, :count]
        packed[row, max_num_logits_per_req] = num_sampled_ptr[row]
        packed[row, max_num_logits_per_req + 1] = num_rejected_ptr[row]
        if num_nans_ptr is not None:
            start, end = map(int, local_cu_num_logits_ptr[row : row + 2])
            packed[row, max_num_logits_per_req + 2] = num_nans_ptr[start:end].sum()


def _unpack_gathered_output_kernel(
    gathered_ptr,
    gathered_stride,
    gathered_src_indices_ptr,
    sampled_token_ids_ptr,
    num_sampled_ptr,
    num_rejected_ptr,
    num_nans_ptr,
    max_num_logits_per_req,
    BLOCK_SIZE,
):
    gathered = rows(gathered_ptr, gathered_stride)
    sampled = sampled_token_ids_ptr.view(-1, max_num_logits_per_req)
    for row in range(gathered_src_indices_ptr.shape[0]):
        source = int(gathered_src_indices_ptr[row])
        sampled[row] = gathered[source, :max_num_logits_per_req]
        num_sampled_ptr[row] = gathered[source, max_num_logits_per_req]
        num_rejected_ptr[row] = gathered[source, max_num_logits_per_req + 1]
        if num_nans_ptr is not None:
            num_nans_ptr[row] = gathered[source, max_num_logits_per_req + 2]


def _pack_logprobs_kernel(
    send_ids_ptr,
    send_ids_stride,
    send_logprobs_ptr,
    send_logprobs_stride,
    src_ids_ptr,
    src_ids_stride,
    src_logprobs_ptr,
    src_logprobs_stride,
    selected_token_ranks_ptr,
    local_cu_num_logits_ptr,
    max_num_logits_per_req,
    num_logprob_cols,
    num_src_cols,
    BLOCK_SIZE,
):
    send_ids, send_logs = rows(send_ids_ptr, send_ids_stride), rows(send_logprobs_ptr, send_logprobs_stride)
    ids, logs = rows(src_ids_ptr, src_ids_stride), rows(src_logprobs_ptr, src_logprobs_stride)
    for req in range(local_cu_num_logits_ptr.shape[0] - 1):
        start, end = map(int, local_cu_num_logits_ptr[req : req + 2])
        count = min(num_src_cols, num_logprob_cols)
        for pos in range(end - start):
            source, dest = start + pos, req * max_num_logits_per_req + pos
            send_ids[dest, :num_logprob_cols] = 0
            send_logs[dest, :num_logprob_cols] = -float("inf")
            send_ids[dest, :count] = ids[source, :count]
            send_logs[dest, :count] = logs[source, :count]
            send_ids[dest, num_logprob_cols] = selected_token_ranks_ptr[source]


def _unpack_logprobs_kernel(
    gathered_ids_ptr,
    gathered_ids_stride,
    gathered_logprobs_ptr,
    gathered_logprobs_stride,
    gathered_src_indices_ptr,
    cu_num_logits_ptr,
    logprob_token_ids_ptr,
    logprobs_ptr,
    selected_token_ranks_ptr,
    max_num_logits_per_req,
    num_logprob_cols,
    BLOCK_SIZE,
):
    ids, logs = rows(gathered_ids_ptr, gathered_ids_stride), rows(gathered_logprobs_ptr, gathered_logprobs_stride)
    output_ids = logprob_token_ids_ptr.view(-1, num_logprob_cols)
    output_logs = logprobs_ptr.view(-1, num_logprob_cols)
    for req in range(gathered_src_indices_ptr.shape[0]):
        start, end = map(int, cu_num_logits_ptr[req : req + 2])
        source = int(gathered_src_indices_ptr[req]) * max_num_logits_per_req
        count = end - start
        output_ids[start:end] = ids[source : source + count, :num_logprob_cols]
        output_logs[start:end] = logs[source : source + count, :num_logprob_cols]
        selected_token_ranks_ptr[start:end] = ids[source : source + count, num_logprob_cols]
