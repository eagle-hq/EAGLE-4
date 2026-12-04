# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM (Apache-2.0): the Triton kernels of vllm/v1/worker/gpu/structured_outputs.py, rewritten in torch.
# Modified by Eagle AI Corp: torch operations on CPU tensors behind the argument list of each kernel.
# Notices and license texts: THIRD_PARTY_NOTICES.md and LICENSES/.
"""The grammar bitmask of structured outputs."""

import torch

from eagle_harness.vllm.runner_kernels.constants import BIT_WORD, NEG_INF
from eagle_harness.vllm.runner_kernels.utils import rows


def _apply_grammar_bitmask_kernel(
    logits_ptr,
    logits_stride,
    logits_indices_ptr,
    cu_num_logits_ptr,
    bitmask_ptr,
    bitmask_stride,
    vocab_size,
    MASK_STRIDE,
    BLOCK_SIZE,
):
    logits = rows(logits_ptr, logits_stride)
    bitmask = rows(bitmask_ptr, bitmask_stride)
    keys = torch.arange(vocab_size)
    for mask_row in range(logits_indices_ptr.shape[0]):
        req, pos = divmod(int(logits_indices_ptr[mask_row]), MASK_STRIDE)
        start, end = map(int, cu_num_logits_ptr[req : req + 2])
        if pos >= end - start:
            continue
        blocked = bitmask[mask_row, keys // BIT_WORD] >> keys % BIT_WORD & 1 == 0
        logits[start + pos, :vocab_size].masked_fill_(blocked, NEG_INF)
