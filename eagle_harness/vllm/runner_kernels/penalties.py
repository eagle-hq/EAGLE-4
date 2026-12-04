# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM (Apache-2.0): the Triton kernels of vllm/v1/worker/gpu/sample/penalties.py, rewritten in torch.
# Modified by Eagle AI Corp: torch operations on CPU tensors behind the argument list of each kernel.
# Notices and license texts: THIRD_PARTY_NOTICES.md and LICENSES/.
"""The repetition, frequency and presence penalties."""

import torch

from eagle_harness.vllm.runner_kernels.constants import BIT_WORD
from eagle_harness.vllm.runner_kernels.utils import rows, f32, fma32


def _penalties_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    token_ids_ptr,
    expanded_local_pos_ptr,
    repetition_penalty_ptr,
    frequency_penalty_ptr,
    presence_penalty_ptr,
    prompt_bin_mask_ptr,
    prompt_bin_mask_stride,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    vocab_size,
    BLOCK_SIZE,
):
    logits = rows(logits_ptr, logits_stride)
    counts = rows(output_bin_counts_ptr, output_bin_counts_stride)
    prompt = rows(prompt_bin_mask_ptr, prompt_bin_mask_stride)
    keys = torch.arange(vocab_size)
    for row in range(logits_ptr.shape[0]):
        req = int(expanded_idx_mapping_ptr[row])
        rep, freq, pres = (repetition_penalty_ptr[req], frequency_penalty_ptr[req], presence_penalty_ptr[req])
        if float(rep) == 1.0 and float(freq) == 0.0 and (float(pres) == 0.0):
            continue
        count = counts[req, :vocab_size].clone()
        pos = int(expanded_local_pos_ptr[row])
        ids = token_ids_ptr[row - pos + 1 : row + 1].long()
        count.scatter_add_(0, ids, torch.ones_like(ids, dtype=count.dtype))
        seen = count > 0
        values = logits[row, :vocab_size].float()
        if float(rep) != 1.0:
            in_prompt = (prompt[req, keys // BIT_WORD] >> keys % BIT_WORD & 1).bool()
            scale = torch.where(in_prompt | seen, rep, f32(1))
            values = values * torch.where(values > 0, 1.0 / scale, scale)
        values = fma32(-freq, count, values)
        values = fma32(-pres, seen, values)
        logits[row, :vocab_size].copy_(values)


def _bincount_kernel(
    expanded_idx_mapping_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    prompt_len_ptr,
    prefill_len_ptr,
    prompt_bin_mask_ptr,
    prompt_bin_mask_stride,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    BLOCK_SIZE,
):
    tokens = rows(all_token_ids_ptr, all_token_ids_stride)
    prompt = rows(prompt_bin_mask_ptr, prompt_bin_mask_stride)
    counts = rows(output_bin_counts_ptr, output_bin_counts_stride)
    for row in range(expanded_idx_mapping_ptr.shape[0]):
        req = int(expanded_idx_mapping_ptr[row])
        prompt_len = int(prompt_len_ptr[req])
        prefill_len = int(prefill_len_ptr[req])
        ids = tokens[req, :prompt_len].long().unique()
        words = torch.zeros(prompt.shape[1], dtype=torch.int64)
        words.scatter_add_(0, ids // BIT_WORD, 1 << (ids % BIT_WORD))
        prompt[req].bitwise_or_(words.to(prompt.dtype))
        ids = tokens[req, prompt_len:prefill_len].long()
        counts[req].scatter_add_(0, ids, torch.ones_like(ids, dtype=counts.dtype))
