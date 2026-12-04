# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM (Apache-2.0): the Triton kernels of vllm/v1/worker/gpu/input_batch.py, rewritten in torch.
# Modified by Eagle AI Corp: torch operations on CPU tensors behind the argument list of each kernel.
# Notices and license texts: THIRD_PARTY_NOTICES.md and LICENSES/.
"""The input batch of a step and its update after sampling."""

import torch

from eagle_harness.vllm.runner_kernels.utils import rows, vector


def _prepare_prefill_inputs_kernel(
    input_ids_ptr,
    next_prefill_tokens_ptr,
    next_prefill_tokens_stride,
    num_lookahead,
    idx_mapping_ptr,
    query_start_loc_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    prefill_lens_ptr,
    num_computed_tokens_ptr,
    BLOCK_SIZE,
    LOOKAHEAD_BLOCK,
):
    ids = vector(input_ids_ptr)
    ahead = rows(next_prefill_tokens_ptr, next_prefill_tokens_stride)
    tokens = rows(all_token_ids_ptr, all_token_ids_stride)
    for batch in range(idx_mapping_ptr.shape[0]):
        req = int(idx_mapping_ptr[batch])
        done, length = (int(num_computed_tokens_ptr[req]), int(prefill_lens_ptr[req]))
        if done >= length:
            continue
        start, end = map(int, query_start_loc_ptr[batch : batch + 2])
        ids[start:end].copy_(tokens[req, done : done + end - start])
        for step in range(num_lookahead):
            pos = done + end - start + step
            ahead[step, req] = tokens[req, pos] if pos < length else 0


def _prepare_pos_seq_lens_kernel(
    pos_ptr, seq_lens_ptr, idx_mapping_ptr, query_start_loc_ptr, num_computed_tokens_ptr, max_num_reqs, BLOCK_SIZE
):
    n = idx_mapping_ptr.shape[0]
    seq_lens_ptr[n:max_num_reqs] = 0
    for batch in range(n):
        req = int(idx_mapping_ptr[batch])
        start, end = map(int, query_start_loc_ptr[batch : batch + 2])
        done = int(num_computed_tokens_ptr[req])
        seq_lens_ptr[batch] = done + end - start
        pos_ptr[start:end] = torch.arange(done, done + end - start)


def _combine_sampled_and_draft_tokens_kernel(
    input_ids_ptr,
    idx_mapping_ptr,
    last_sampled_tokens_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    prefill_len_ptr,
    draft_tokens_ptr,
    draft_tokens_stride,
    cu_num_logits_ptr,
    logits_indices_ptr,
    BLOCK_SIZE,
    NUM_NEW_SAMPLED_TOKENS=1,
):
    drafts = rows(draft_tokens_ptr, draft_tokens_stride)
    for batch in range(idx_mapping_ptr.shape[0]):
        req = int(idx_mapping_ptr[batch])
        start, end = map(int, cu_num_logits_ptr[batch : batch + 2])
        count = end - start
        stop = int(query_start_loc_ptr[batch + 1])
        first = stop - count
        logits_indices_ptr[start:end] = torch.arange(first, stop)
        seq_len, prefill = (int(seq_lens_ptr[batch]), int(prefill_len_ptr[req]))
        if seq_len <= prefill:
            continue
        if NUM_NEW_SAMPLED_TOKENS and seq_len - count >= prefill:
            input_ids_ptr[first] = last_sampled_tokens_ptr[req]
        num_draft = count - NUM_NEW_SAMPLED_TOKENS
        if num_draft > 0:
            input_ids_ptr[stop - num_draft : stop].copy_(drafts[req, :num_draft])


def _get_num_sampled_and_rejected_kernel(
    num_sampled_ptr, num_rejected_ptr, seq_lens_ptr, cu_num_logits_ptr, idx_mapping_ptr, prefill_len_ptr
):
    n = idx_mapping_ptr.shape[0]
    chunk = seq_lens_ptr[:n] < prefill_len_ptr[idx_mapping_ptr[:n].long()]
    num_sampled_ptr[:n].masked_fill_(chunk, 0)
    num_rejected_ptr[:n] = torch.where(
        chunk, 0, cu_num_logits_ptr[1 : n + 1] - cu_num_logits_ptr[:n] - num_sampled_ptr[:n]
    )


def _post_update_kernel(
    idx_mapping_ptr,
    num_computed_tokens_ptr,
    last_sampled_tokens_ptr,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    sampled_tokens_ptr,
    sampled_tokens_stride,
    num_sampled_ptr,
    num_rejected_ptr,
    query_start_loc_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    total_len_ptr,
    *,
    num_warps=1,
):
    sampled = rows(sampled_tokens_ptr, sampled_tokens_stride)
    tokens = rows(all_token_ids_ptr, all_token_ids_stride)
    counts = rows(output_bin_counts_ptr, output_bin_counts_stride) if output_bin_counts_ptr is not None else None
    for batch in range(idx_mapping_ptr.shape[0]):
        req = int(idx_mapping_ptr[batch])
        if req < 0:
            continue
        total, count = (int(total_len_ptr[req]), int(num_sampled_ptr[batch]))
        if count:
            last_sampled_tokens_ptr[req] = sampled[batch, count - 1]
            total_len_ptr[req] = total + count
            tokens[req, total : total + count].copy_(sampled[batch, :count])
            if counts is not None:
                ids = sampled[batch, :count].long()
                counts[req].scatter_add_(0, ids, torch.ones_like(ids, dtype=counts.dtype))
        query_len = (
            int(query_start_loc_ptr[batch + 1] - query_start_loc_ptr[batch]) if query_start_loc_ptr is not None else 0
        )
        delta = query_len - int(num_rejected_ptr[batch])
        if delta:
            num_computed_tokens_ptr[req] += delta


def _post_update_num_computed_tokens_kernel(idx_mapping_ptr, num_computed_tokens_ptr, query_start_loc_ptr):
    for batch in range(idx_mapping_ptr.shape[0]):
        req = int(idx_mapping_ptr[batch])
        num_computed_tokens_ptr[req] += query_start_loc_ptr[batch + 1] - query_start_loc_ptr[batch]


def _expand_idx_mapping_kernel(
    idx_mapping_ptr, expanded_idx_mapping_ptr, expanded_local_pos_ptr, cu_num_logits_ptr, BLOCK_SIZE
):
    for batch in range(idx_mapping_ptr.shape[0]):
        start, end = map(int, cu_num_logits_ptr[batch : batch + 2])
        expanded_idx_mapping_ptr[start:end] = idx_mapping_ptr[batch]
        expanded_local_pos_ptr[start:end] = torch.arange(end - start)
