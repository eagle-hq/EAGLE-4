# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM (Apache-2.0): the Triton kernels of vllm/v1/worker/gpu/metrics/logits.py, rewritten in torch.
# Modified by Eagle AI Corp: torch operations on CPU tensors behind the argument list of each kernel.
# Notices and license texts: THIRD_PARTY_NOTICES.md and LICENSES/.
"""The count of NaN logits."""

import torch

from eagle_harness.vllm.runner_kernels.utils import rows


def _num_nans_kernel(logits_ptr, logits_stride, num_nans_ptr, vocab_size, BLOCK_SIZE):
    logits = rows(logits_ptr, logits_stride)
    for row in range(logits_ptr.shape[0]):
        num_nans_ptr[row] = torch.isnan(logits[row, :vocab_size]).sum()
