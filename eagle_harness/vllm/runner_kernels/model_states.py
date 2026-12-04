# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM (Apache-2.0): the Triton kernels of vllm/v1/worker/gpu/model_states/mamba_hybrid.py, rewritten in
# torch.
# Modified by Eagle AI Corp: torch operations on CPU tensors behind the argument list of each kernel.
# Notices and license texts: THIRD_PARTY_NOTICES.md and LICENSES/.
"""The accepted counts that hybrid Mamba models keep for each request."""


def _scatter_num_accepted_kernel(idx_mapping_ptr, num_sampled_ptr, num_accepted_ptr):
    for row in range(idx_mapping_ptr.shape[0]):
        req = int(idx_mapping_ptr[row])
        if req >= 0:
            num_accepted_ptr[req] = num_sampled_ptr[row].clamp_min(1)


def _fill_num_accepted_kernel(idx_mapping_ptr, num_accepted_ptr, num_sampled):
    for req in idx_mapping_ptr.tolist():
        if req >= 0:
            num_accepted_ptr[req] = num_sampled
