# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM (Apache-2.0): the Triton kernels of vllm/v1/worker/gpu/spec_decode/rejection_sampler.py, rewritten
# in torch.
# Modified by Eagle AI Corp: torch operations on CPU tensors behind the argument list of each kernel.
# Notices and license texts: THIRD_PARTY_NOTICES.md and LICENSES/.
"""The sampled draft tokens of a batch as one row for each request."""

import torch


def _gather_draft_sampled_kernel(
    draft_sampled_ptr,
    pos_ptr,
    input_ids_ptr,
    positions_ptr,
    logits_indices_ptr,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    prefill_len_ptr,
    num_logits,
    BLOCK_SIZE,
):
    indices = logits_indices_ptr[:num_logits].long()
    positions = positions_ptr[indices]
    local = expanded_local_pos_ptr[:num_logits]
    lengths = prefill_len_ptr[expanded_idx_mapping_ptr[:num_logits].long()]
    placeholder = (local > 0) & (positions - local < lengths)
    draft_sampled_ptr[:num_logits] = torch.where(placeholder, -1, input_ids_ptr[indices])
    pos_ptr[:num_logits].copy_(positions)
