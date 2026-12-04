# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM (Apache-2.0): the Triton kernels of vllm/v1/worker/gpu/sample/logit_bias.py, rewritten in torch.
# Modified by Eagle AI Corp: torch operations on CPU tensors behind the argument list of each kernel.
# Notices and license texts: THIRD_PARTY_NOTICES.md and LICENSES/.
"""The logit bias, the allowed tokens and the stop tokens of a request."""

import torch

from eagle_harness.vllm.runner_kernels.constants import NEG_INF
from eagle_harness.vllm.runner_kernels.utils import rows


def _bias_kernel(
    logits_ptr,
    logits_stride,
    vocab_size,
    expanded_idx_mapping_ptr,
    num_allowed_token_ids_ptr,
    allowed_token_ids_ptr,
    allowed_token_ids_stride,
    num_logit_bias_ptr,
    bias_token_ids_ptr,
    bias_token_ids_stride,
    bias_ptr,
    bias_stride,
    pos_ptr,
    min_lens_ptr,
    num_stop_token_ids_ptr,
    restore_when_all_masked_ptr,
    stop_token_ids_ptr,
    stop_token_ids_stride,
    BLOCK_SIZE,
    LOGITS_BLOCK_SIZE,
    CHECK_ALL_MASKED_ROWS,
):
    logits = rows(logits_ptr, logits_stride)
    allowed = rows(allowed_token_ids_ptr, allowed_token_ids_stride)
    bias_ids = rows(bias_token_ids_ptr, bias_token_ids_stride)
    biases = rows(bias_ptr, bias_stride)
    stop_ids = rows(stop_token_ids_ptr, stop_token_ids_stride)
    for row in range(logits_ptr.shape[0]):
        req = int(expanded_idx_mapping_ptr[row])
        values = logits[row, :vocab_size]
        count = int(num_allowed_token_ids_ptr[req])
        if count:
            ids = allowed[req, :count].long()
            kept = values[ids].clone()
            values.fill_(NEG_INF)
            values[ids] = kept
        count = int(num_logit_bias_ptr[req])
        if count:
            ids = bias_ids[req, :count].long()
            values[ids] += biases[req, :count]
        count = int(num_stop_token_ids_ptr[req])
        if count and int(pos_ptr[row]) + 1 < int(min_lens_ptr[req]):
            ids = stop_ids[req, :count].long()
            restore = CHECK_ALL_MASKED_ROWS and bool(restore_when_all_masked_ptr[req])
            saved = values[ids].clone() if restore else None
            values[ids] = NEG_INF
            if restore and float(values.max()) == NEG_INF:
                finite = torch.isfinite(saved)
                values[ids[finite]] = saved[finite]
