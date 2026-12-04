# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM (Apache-2.0): the Triton kernels of vllm/v1/worker/gpu/spec_decode/rejection_sampler.py,
# vllm/v1/worker/gpu/sample/logprob.py, vllm/v1/worker/gpu/sample/prompt_logprob.py,
# vllm/v1/worker/gpu/sample/trace_replay.py and vllm/v1/worker/gpu/sample/output.py, rewritten in torch.
# Modified by Eagle AI Corp: torch operations on CPU tensors behind the argument list of each kernel.
# Notices and license texts: THIRD_PARTY_NOTICES.md and LICENSES/.
"""Log probabilities, the replay of a sampling trace and the compact sampling mask."""

import torch

from eagle_harness.vllm.runner_kernels.constants import BITS_PER_BYTE
from eagle_harness.vllm.runner_kernels.utils import rows, vector, blocks, sum_tree


def _flatten_sampled_kernel(
    flat_sampled_ptr, sampled_ptr, sampled_stride, num_sampled_ptr, cu_num_logits_ptr, *, num_warps=1
):
    sampled = rows(sampled_ptr, sampled_stride)
    for req in range(cu_num_logits_ptr.shape[0] - 1):
        start = int(cu_num_logits_ptr[req])
        count = int(num_sampled_ptr[req])
        flat_sampled_ptr[start : start + count].copy_(sampled[req, :count])


def _topk_log_softmax_kernel(
    output_ptr, logits_ptr, logits_stride, topk_ids_ptr, topk_ids_stride, topk, vocab_size, BLOCK_SIZE, TOPK_BLOCK_SIZE
):
    logits = rows(logits_ptr, logits_stride)[:, :vocab_size].float()
    ids = rows(topk_ids_ptr, topk_ids_stride)[:, :topk].long()
    for row in range(logits_ptr.shape[0]):
        maximum = logits[row].max()
        partials = blocks(torch.exp(logits[row] - maximum), BLOCK_SIZE, 0.0)
        total = torch.zeros((), dtype=torch.float32)
        for tile in sum_tree(partials):
            total += tile
        output_ptr[row, :topk] = logits[row, ids[row]] - maximum - total.log()


def _ranks_kernel(output_ptr, logits_ptr, logits_stride, token_ids_ptr, vocab_size, BLOCK_SIZE):
    logits = rows(logits_ptr, logits_stride)[:, :vocab_size]
    for row in range(logits_ptr.shape[0]):
        token = int(token_ids_ptr[row])
        rank = (logits[row] >= logits[row, token]).sum()
        # The source counts masked -inf lanes when the selected logit is -inf.
        if bool(torch.isneginf(logits[row, token])):
            rank += (-vocab_size) % BLOCK_SIZE
        output_ptr[row] = rank


def _fill_logprob_token_ids_kernel(
    out_token_ids_ptr,
    out_token_ids_stride,
    out_valid_mask_ptr,
    out_valid_mask_stride,
    sampled_token_ids_ptr,
    topk_indices_ptr,
    topk_indices_stride,
    expanded_idx_mapping_ptr,
    num_per_req_token_ids_ptr,
    per_req_token_ids_ptr,
    per_req_token_ids_stride,
    NUM_TOPK,
    PADDED_COLS,
):
    output = rows(out_token_ids_ptr, out_token_ids_stride)
    valid = rows(out_valid_mask_ptr, out_valid_mask_stride)
    topk = rows(topk_indices_ptr, topk_indices_stride)
    custom = rows(per_req_token_ids_ptr, per_req_token_ids_stride)
    for row in range(sampled_token_ids_ptr.shape[0]):
        req = int(expanded_idx_mapping_ptr[row])
        output[row, 0] = sampled_token_ids_ptr[row]
        valid[row, 0] = True
        count = int(num_per_req_token_ids_ptr[req])
        source = custom[req] if count else topk[row]
        count = count or NUM_TOPK
        output[row, 1 : count + 1].copy_(source[:count])
        valid[row, 1 : count + 1] = True


def _prompt_logprobs_token_ids_kernel(
    prompt_logprobs_token_ids_ptr,
    query_start_loc_ptr,
    idx_mapping_ptr,
    num_computed_tokens_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    BLOCK_SIZE,
):
    tokens = rows(all_token_ids_ptr, all_token_ids_stride)
    for row in range(idx_mapping_ptr.shape[0]):
        req = int(idx_mapping_ptr[row])
        start, end = map(int, query_start_loc_ptr[row : row + 2])
        position = int(num_computed_tokens_ptr[req]) + 1
        prompt_logprobs_token_ids_ptr[start:end].copy_(tokens[req, position : position + end - start])


def _trace_replay_kernel(
    sampled_ptr,
    idx_mapping_ptr,
    trace_token_ids_ptr,
    trace_token_ids_stride,
    trace_len_ptr,
    total_len_ptr,
    prompt_len_ptr,
):
    tokens = rows(trace_token_ids_ptr, trace_token_ids_stride)
    sampled = vector(sampled_ptr)
    for row in range(idx_mapping_ptr.shape[0]):
        req = int(idx_mapping_ptr[row])
        if req < 0:
            continue
        step = int(total_len_ptr[req] - prompt_len_ptr[req])
        if 0 <= step < int(trace_len_ptr[req]):
            sampled[row] = tokens[req, step]


def _compact_sampling_mask_kernel(
    logits_ptr,
    logits_row_stride,
    logits_col_stride,
    cu_num_logits_ptr,
    num_sampled_tokens_ptr,
    token_ids_ptr,
    token_ids_row_stride,
    packed_mask_ptr,
    packed_mask_row_stride,
    counts_ptr,
    vocab_size,
    max_num_kept,
    ROWS_PER_REQUEST,
    BLOCK_SIZE,
):
    logits = logits_ptr.as_strided((logits_ptr.shape[0], vocab_size), (logits_row_stride, logits_col_stride))
    ids = rows(token_ids_ptr, token_ids_row_stride)
    masks = rows(packed_mask_ptr, packed_mask_row_stride)
    for row in range(num_sampled_tokens_ptr.shape[0] * ROWS_PER_REQUEST):
        req, slot = divmod(row, ROWS_PER_REQUEST)
        if slot >= int(num_sampled_tokens_ptr[req]):
            counts_ptr[row] = 0
            continue
        source = int(cu_num_logits_ptr[req]) + slot
        keep = torch.isfinite(logits[source])
        selected = keep.nonzero().flatten()
        counts_ptr[row] = selected.numel()
        count = min(max_num_kept, selected.numel())
        ids[row, :count] = selected[:count]
        padded = blocks(keep.to(torch.int32), BITS_PER_BYTE, 0)
        packed = (padded << torch.arange(BITS_PER_BYTE)).sum(dim=1)
        masks[row, : packed.numel()] = packed.to(torch.uint8)
