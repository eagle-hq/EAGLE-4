# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM (Apache-2.0): the Triton kernels of vllm/v1/worker/gpu/sample/gumbel.py, rewritten in torch.
# Modified by Eagle AI Corp: torch operations on CPU tensors behind the argument list of each kernel.
# Notices and license texts: THIRD_PARTY_NOTICES.md and LICENSES/.
"""Temperature and Gumbel sampling."""

import torch

from eagle_harness.vllm.runner_kernels.constants import BIT_WORD
from eagle_harness.vllm.runner_kernels.counter_random import gumbel_scores
from eagle_harness.vllm.runner_kernels.utils import rows, blocks, f32


def _temperature_kernel(logits_ptr, logits_stride, expanded_idx_mapping_ptr, temperature_ptr, vocab_size, BLOCK_SIZE):
    logits = rows(logits_ptr, logits_stride)
    for row in range(logits_ptr.shape[0]):
        temp = temperature_ptr[int(expanded_idx_mapping_ptr[row])].float()
        if float(temp) not in (0.0, 1.0):
            logits[row, :vocab_size].copy_(logits[row, :vocab_size].float() / temp)


def _gumbel_sample_kernel(
    local_argmax_ptr,
    local_argmax_stride,
    local_max_ptr,
    local_max_stride,
    logits_cache_ptr,
    logits_cache_stride_0,
    logits_cache_stride_1,
    logits_cache_col_ptr,
    logits_cache_source_ptr,
    logits_cache_source_stride,
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    seeds_ptr,
    pos_ptr,
    temp_ptr,
    vocab_size,
    BLOCK_SIZE,
    IS_DRAFTING,
    APPLY_TEMPERATURE,
    USE_FP64,
    PER_TOKEN_COL,
):
    logits = rows(logits_ptr, logits_stride)
    maxima = rows(local_max_ptr, local_max_stride)
    indices = rows(local_argmax_ptr, local_argmax_stride)
    source = rows(logits_cache_source_ptr, logits_cache_source_stride) if logits_cache_ptr is not None else None
    keys = torch.arange(vocab_size, dtype=torch.int64)
    for row in range(logits_ptr.shape[0]):
        req = int(expanded_idx_mapping_ptr[row])
        temp = temp_ptr[req].float() if req >= 0 else f32(0)
        seed = int(seeds_ptr[req]) if req >= 0 else 0
        pos = int(pos_ptr[row])
        if logits_cache_ptr is not None:
            col = int(logits_cache_col_ptr[row]) if PER_TOKEN_COL else int(logits_cache_col_ptr)
            if req >= 0:
                cache = logits_cache_ptr.as_strided(
                    (req + 1, col + 1, vocab_size), (logits_cache_stride_0, logits_cache_stride_1, 1)
                )
                cache[req, col].copy_(source[row, :vocab_size])
            seed ^= col << BIT_WORD
        scores = gumbel_scores(
            logits[row, :vocab_size], keys, seed, pos, temp, IS_DRAFTING, USE_FP64, APPLY_TEMPERATURE
        )
        scores = blocks(scores, BLOCK_SIZE)
        value, index = scores.max(dim=-1)
        indices[row, : (vocab_size + BLOCK_SIZE - 1) // BLOCK_SIZE] = (
            index[: (vocab_size + BLOCK_SIZE - 1) // BLOCK_SIZE]
            + torch.arange((vocab_size + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
        )
        maxima[row, : (vocab_size + BLOCK_SIZE - 1) // BLOCK_SIZE].copy_(
            value[: (vocab_size + BLOCK_SIZE - 1) // BLOCK_SIZE]
        )
