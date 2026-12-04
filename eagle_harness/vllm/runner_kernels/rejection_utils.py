# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM (Apache-2.0): the Triton kernels of vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py,
# rewritten in torch.
# Modified by Eagle AI Corp: torch operations on CPU tensors behind the argument list of each kernel.
# Notices and license texts: THIRD_PARTY_NOTICES.md and LICENSES/.
"""Row views and the log-sum-exp over vocabulary blocks of the rejection kernels."""

import torch

from eagle_harness.vllm.runner_kernels.utils import blocks, rows, sum_tree


def draft_row(tensor, stride0, stride1, req, step, vocab):
    return tensor.as_strided((vocab,), (1,), tensor.storage_offset() + req * stride0 + step * stride1)


def global_lse(maxima, max_stride, sums, sum_stride, row, count, padded):
    maximum = blocks(rows(maxima, max_stride)[row, :count], padded).squeeze(0)
    partials = blocks(rows(sums, sum_stride)[row, :count], padded, 0.0).squeeze(0)
    largest = maximum.max()
    return largest + sum_tree(partials * torch.exp(maximum - largest)).log()
