# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM (Apache-2.0): the Triton kernels of vllm/v1/worker/gpu/sample/min_p.py, rewritten in torch.
# Modified by Eagle AI Corp: torch operations on CPU tensors behind the argument list of each kernel.
# Notices and license texts: THIRD_PARTY_NOTICES.md and LICENSES/.
"""The min-p filter."""

from eagle_harness.vllm.runner_kernels.constants import NEG_INF
from eagle_harness.vllm.runner_kernels.utils import rows


def _min_p_kernel(logits_ptr, logits_stride, expanded_idx_mapping_ptr, min_p_ptr, vocab_size, BLOCK_SIZE):
    logits = rows(logits_ptr, logits_stride)
    for row in range(logits_ptr.shape[0]):
        minimum = min_p_ptr[int(expanded_idx_mapping_ptr[row])].float()
        if float(minimum) == 0.0:
            continue
        values = logits[row, :vocab_size]
        threshold = values.max().float() + minimum.log()
        values.masked_fill_(values < threshold, NEG_INF)
