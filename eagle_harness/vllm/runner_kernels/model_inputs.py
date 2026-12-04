# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM (Apache-2.0): the Triton kernels of vllm/v1/worker/gpu/model_states/prompt_embeds.py,
# vllm/v1/worker/gpu/mm/rope.py and vllm/v1/worker/gpu/cp_utils.py, rewritten in torch.
# Modified by Eagle AI Corp: torch operations on CPU tensors behind the argument list of each kernel.
# Notices and license texts: THIRD_PARTY_NOTICES.md and LICENSES/.
"""Prompt embeddings, rotary positions and the local lengths of context parallelism."""

import torch

from eagle_harness.vllm.runner_kernels.utils import rows, cpu_pointer


def _apply_prompt_embeds_kernel(
    inputs_embeds_ptr,
    inputs_embeds_stride,
    embeds_ptrs_ptr,
    mask_ptrs_ptr,
    embeds_lens_ptr,
    idx_mapping_ptr,
    query_start_loc_ptr,
    num_computed_tokens_ptr,
    hidden_size,
    TOKEN_BLOCK,
    BLOCK_SIZE,
):
    output = rows(inputs_embeds_ptr, inputs_embeds_stride)
    for row in range(idx_mapping_ptr.shape[0]):
        req = int(idx_mapping_ptr[row])
        length = int(embeds_lens_ptr[req])
        computed = int(num_computed_tokens_ptr[req])
        if computed >= length:
            continue
        start, end = map(int, query_start_loc_ptr[row : row + 2])
        count = min(end - start, length - computed)
        source = cpu_pointer(embeds_ptrs_ptr[req], length * hidden_size, inputs_embeds_ptr.dtype).view(
            length, hidden_size
        )
        selected = torch.arange(count)
        if int(mask_ptrs_ptr[req]):
            mask = cpu_pointer(mask_ptrs_ptr[req], computed + count, torch.uint8)
            selected = selected[mask[computed : computed + count] == 0]
        output[start + selected, :hidden_size] = source[computed + selected]


def _prepare_rope_positions_kernel(
    positions_ptr,
    positions_stride,
    prefill_positions_ptr,
    prefill_positions_stride0,
    prefill_positions_stride1,
    prefill_delta_ptr,
    idx_mapping_ptr,
    query_start_loc_ptr,
    prefill_lens_ptr,
    num_computed_tokens_ptr,
    BLOCK_SIZE,
    NUM_DIMS,
):
    output = rows(positions_ptr, positions_stride)
    prefill = prefill_positions_ptr.as_strided(
        (prefill_lens_ptr.numel(), NUM_DIMS, prefill_positions_stride1),
        (prefill_positions_stride0, prefill_positions_stride1, 1),
    )
    for row in range(idx_mapping_ptr.shape[0]):
        req = int(idx_mapping_ptr[row])
        start, end = map(int, query_start_loc_ptr[row : row + 2])
        done = int(num_computed_tokens_ptr[req])
        if done < int(prefill_lens_ptr[req]):
            output[:NUM_DIMS, start:end].copy_(prefill[req, :, done : done + end - start])
        else:
            output[:NUM_DIMS, start:end] = torch.arange(done, done + end - start) + prefill_delta_ptr[req]


def _dcp_local_seq_lens_kernel(
    out_ptr, seq_lens_ptr, dcp_size, dcp_rank, cp_interleave, num_reqs, max_num_reqs, BLOCK_SIZE
):
    lengths = seq_lens_ptr[:num_reqs]
    rounds = lengths // (dcp_size * cp_interleave)
    remainder = (lengths % (dcp_size * cp_interleave) - dcp_rank * cp_interleave).clamp(0, cp_interleave)
    out_ptr[:num_reqs] = rounds * cp_interleave + remainder
    out_ptr[num_reqs:max_num_reqs] = 0
