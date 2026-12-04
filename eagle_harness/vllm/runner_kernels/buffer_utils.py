# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM (Apache-2.0): the Triton kernels of vllm/v1/worker/gpu/buffer_utils.py, rewritten in torch.
# Modified by Eagle AI Corp: torch operations on CPU tensors behind the argument list of each kernel.
# Notices and license texts: THIRD_PARTY_NOTICES.md and LICENSES/.
"""The staged writes of a runner buffer."""

from eagle_harness.vllm.runner_kernels.utils import int32_pointer, vector


def _apply_write_kernel(
    output_ptr,
    output_stride,
    write_indices_ptr,
    write_starts_ptr,
    write_contents_ptr,
    write_cu_lens_ptr,
    write_group_ids_ptr,
    BLOCK_SIZE,
    MULTI_GROUP,
):
    for write in range(write_indices_ptr.shape[0]):
        row = int(write_indices_ptr[write])
        start = int(write_starts_ptr[write])
        lo = int(write_cu_lens_ptr[write - 1]) if write else 0
        hi = int(write_cu_lens_ptr[write])
        if MULTI_GROUP:
            group = int(write_group_ids_ptr[write])
            offset = row * int(output_stride[group]) + start
            target = int32_pointer(output_ptr[group], offset + hi - lo)
        else:
            offset = row * output_stride + start
            target = vector(output_ptr)
        target[offset : offset + hi - lo].copy_(write_contents_ptr[lo:hi])
