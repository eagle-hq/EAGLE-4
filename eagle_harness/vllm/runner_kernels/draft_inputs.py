# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM (Apache-2.0): the Triton kernels of
# vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py, rewritten in torch.
# Modified by Eagle AI Corp: torch operations on CPU tensors behind the argument list of each kernel.
# Notices and license texts: THIRD_PARTY_NOTICES.md and LICENSES/.
"""The inputs of a draft model that follows the target's hidden states."""

import torch

from eagle_harness.vllm.runner_kernels.utils import rows, vector


def _prepare_prefill_inputs_kernel(
    last_token_indices_ptr,
    draft_current_step_ptr,
    draft_input_ids_ptr,
    draft_positions_ptr,
    draft_query_start_loc_ptr,
    draft_seq_lens_ptr,
    target_input_ids_ptr,
    target_positions_ptr,
    idx_mapping_ptr,
    last_sampled_ptr,
    next_prefill_tokens_ptr,
    num_sampled_ptr,
    num_rejected_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    max_num_reqs,
    BLOCK_SIZE,
):
    n = idx_mapping_ptr.shape[0]
    for batch in range(n):
        req = int(idx_mapping_ptr[batch])
        start, end = map(int, query_start_loc_ptr[batch : batch + 2])
        length = end - start - int(num_rejected_ptr[batch])
        last = start + length - 1
        token = last_sampled_ptr[req] if int(num_sampled_ptr[batch]) > 0 else vector(next_prefill_tokens_ptr)[req]
        draft_input_ids_ptr[start:last].copy_(target_input_ids_ptr[start + 1 : last + 1])
        draft_input_ids_ptr[last] = token
        last_token_indices_ptr[batch] = last
        draft_positions_ptr[start : last + 1].copy_(target_positions_ptr[start : last + 1])
        draft_query_start_loc_ptr[batch] = start
        draft_seq_lens_ptr[batch] = seq_lens_ptr[batch]
    draft_current_step_ptr.fill_(0)
    draft_query_start_loc_ptr[n : max_num_reqs + 1] = query_start_loc_ptr[n]
    draft_seq_lens_ptr[n:max_num_reqs] = 0
    last_token_indices_ptr[n:max_num_reqs] = 0


def _prepare_decode_inputs_kernel(
    draft_tokens_ptr,
    draft_tokens_stride,
    target_seq_lens_ptr,
    num_rejected_ptr,
    input_ids_ptr,
    positions_ptr,
    sample_src_positions_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    max_model_len,
    max_num_reqs,
    BLOCK_SIZE,
    ADVANCE_DRAFT_POSITIONS,
):
    n = draft_tokens_ptr.shape[0]
    drafts = rows(draft_tokens_ptr, draft_tokens_stride)
    input_ids_ptr[:n].copy_(drafts[:n, 0])
    sample_src_positions_ptr[:n] += 1
    lens = target_seq_lens_ptr[:n] - num_rejected_ptr[:n]
    if ADVANCE_DRAFT_POSITIONS:
        positions_ptr[:n] = (positions_ptr[:n] + 1).clamp_max(max_model_len - 1)
        lens = (lens + 1).clamp_max(max_model_len)
    seq_lens_ptr[:n].copy_(lens)
    seq_lens_ptr[n:max_num_reqs] = 0
    query_start_loc_ptr[: max_num_reqs + 1] = torch.arange(max_num_reqs + 1).clamp_max(n)


def _update_draft_inputs_kernel(
    output_draft_tokens_ptr,
    output_draft_tokens_stride,
    next_input_hidden_states_ptr,
    next_input_hidden_states_stride,
    input_ids_ptr,
    positions_ptr,
    sample_src_positions_ptr,
    seq_lens_ptr,
    draft_tokens_ptr,
    current_draft_step_ptr,
    hidden_states_ptr,
    hidden_states_stride,
    hidden_size,
    max_model_len,
    num_speculative_steps,
    BLOCK_SIZE,
    ADVANCE_DRAFT_POSITIONS,
):
    n = draft_tokens_ptr.shape[0]
    step = int(current_draft_step_ptr)
    output = rows(output_draft_tokens_ptr, output_draft_tokens_stride)
    output[:n, step].copy_(draft_tokens_ptr[:n])
    if step >= num_speculative_steps - 1:
        return
    sample_src_positions_ptr[:n] += 1
    input_ids_ptr[:n].copy_(draft_tokens_ptr[:n])
    rows(next_input_hidden_states_ptr, next_input_hidden_states_stride)[:n, :hidden_size].copy_(
        rows(hidden_states_ptr, hidden_states_stride)[:n, :hidden_size]
    )
    if ADVANCE_DRAFT_POSITIONS:
        positions_ptr[:n] = (positions_ptr[:n] + 1).clamp_max(max_model_len - 1)
        seq_lens_ptr[:n] = (seq_lens_ptr[:n] + 1).clamp_max(max_model_len)
