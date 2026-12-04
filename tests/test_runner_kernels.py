# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""The torch kernels of Model Runner V2 against the Triton kernels of vLLM that they stand in for.

Each case launches a kernel of the engine through Triton's CPU backend and the torch function registered for it on
equal arguments. Integer outputs and the bits of the counter-based random numbers are compared exactly, whereas exp
and log can differ in their last bits.

The cases need vLLM's CPU build and a Triton that compiles for a CPU. ``tests/triton_probe.py`` switches Triton to its
interpreter in a process without a GPU, and the interpreter cannot run every kernel of the engine. Beside the tests
that import the probe the cases therefore skip, and ``pytest tests/test_runner_kernels.py`` runs them.
"""

import os

import pytest
import torch

pytest.importorskip("triton.backends", reason="needs Triton")
pytest.importorskip("vllm.triton_utils.dispatcher", reason="needs a vLLM with the kernel registry")

from triton.backends import backends  # noqa: E402
from triton.runtime.driver import driver  # noqa: E402
from vllm.platforms import current_platform  # noqa: E402

from tests import runner_kernel_cases as cases  # noqa: E402

pytestmark = pytest.mark.skipif(
    not current_platform.is_cpu() or "cpu" not in backends, reason="needs vLLM's CPU build and Triton's CPU backend"
)


@pytest.fixture(autouse=True)
def cpu_backend_on_one_thread():
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("Triton interprets its kernels in this process, run this file on its own")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    driver.set_active_to_cpu()  # Triton takes its CPU backend by itself only on a host without a GPU driver
    yield
    driver.reset_active()
    torch.set_num_threads(threads)


@pytest.mark.parametrize("requests", [1, 2, 3, 5])
@pytest.mark.parametrize("drafts", [1, 2, 5])
@pytest.mark.parametrize("group", [cases.CaseGroup.STRUCTURE, cases.CaseGroup.SAMPLING, cases.CaseGroup.METRICS])
def test_kernel_matrix(requests, drafts, group):
    cases.REQUEST_COUNTS = (requests,)
    cases.DRAFT_COUNTS = (drafts,)
    getattr(cases, group.value)()


def test_counter_bits():
    cases.random_bits()


@pytest.mark.parametrize("requests", [1, 2, 3, 5])
@pytest.mark.parametrize("drafts", [1, 2, 5])
def test_auxiliary_matrix(requests, drafts):
    cases.auxiliary(requests, drafts)
    cases.thinking(requests, drafts)
    cases.shards(requests, drafts)
    cases.acceptance(requests, drafts)
    cases.watermark(requests, drafts)
    cases.mamba(requests, drafts)
    cases.context_parallel(requests, drafts)


@pytest.mark.parametrize("requests", [1, 2, 3, 5])
@pytest.mark.parametrize("drafts", [1, 2, 5])
@pytest.mark.parametrize("mode", list(cases.SamplingMode))
@pytest.mark.parametrize("has_draft", [False, True])
def test_rejection_matrix(requests, drafts, mode, has_draft):
    cases.rejection(requests, drafts, mode, has_draft, False)


@pytest.mark.parametrize("requests", [1, 2, 3, 5])
@pytest.mark.parametrize("drafts", [1, 2, 5])
@pytest.mark.parametrize("has_draft", [False, True])
def test_block_rejection_matrix(requests, drafts, has_draft):
    cases.rejection(requests, drafts, cases.SamplingMode.MIXED, has_draft, True)


@pytest.mark.parametrize("requests", [1, 2, 3, 5])
@pytest.mark.parametrize("drafts", [1, 2, 5])
@pytest.mark.parametrize("mode", [cases.SamplingMode.GREEDY, cases.SamplingMode.SAMPLED])
def test_sampling_modes(requests, drafts, mode):
    cases.REQUEST_COUNTS = (requests,)
    cases.DRAFT_COUNTS = (drafts,)
    cases.sampling(mode)


@pytest.fixture(scope="session", autouse=True)
def kernel_comparison_counts(record_testsuite_property):
    yield
    for name, count in sorted(cases.RESULTS.items()):
        record_testsuite_property(name, count)


def test_block_verification_scalar_mask():
    """Keep the source's false scalar mask even when the CPU backend miscompiles it."""
    from vllm.triton_utils.dispatcher import KernelOverride
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import _rejection_kernel as kernel

    from eagle_harness.vllm.runner_kernels.rejection import _rejection_kernel as implementation

    uniform = cases.rng.philox_rand32(0, 0)
    prefix_ratio = (uniform + 1) / 2
    arguments = dict(
        sampled_ptr=torch.full((1, 2), -1, dtype=torch.int64),
        sampled_stride=2,
        rejected_steps_ptr=torch.full((1,), -1, dtype=torch.int32),
        target_rejected_logsumexp_ptr=torch.zeros(1),
        draft_rejected_logsumexp_ptr=torch.zeros(1),
        target_logits_ptr=torch.tensor([[0.0, -float("inf")], [0.0, -float("inf")]]),
        target_logits_stride=2,
        target_local_argmax_ptr=torch.zeros(2, 1, dtype=torch.int64),
        target_local_argmax_stride=1,
        target_local_max_ptr=torch.zeros(2, 1),
        target_local_max_stride=1,
        target_local_sumexp_ptr=torch.ones(2, 1),
        target_local_sumexp_stride=1,
        draft_sampled_ptr=torch.tensor([-1, 0, 0], dtype=torch.int32),
        draft_logits_ptr=None,
        draft_logits_stride_0=0,
        draft_logits_stride_1=0,
        draft_local_max_ptr=torch.zeros(2, 1),
        draft_local_max_stride=1,
        draft_local_sumexp_ptr=torch.ones(2, 1),
        draft_local_sumexp_stride=1,
        cu_num_logits_ptr=torch.tensor([0, 2], dtype=torch.int32),
        idx_mapping_ptr=torch.zeros(1, dtype=torch.int32),
        temp_ptr=torch.ones(1),
        seed_ptr=torch.zeros(1, dtype=torch.int64),
        pos_ptr=torch.zeros(2, dtype=torch.int64),
        synthetic_conditional_rates_ptr=None,
        cumulative_log_p_ptr=prefix_ratio.log().repeat(2),
        local_residual_mass_ptr=torch.zeros(2, 1),
        local_residual_mass_stride=1,
        vocab_num_blocks=1,
        PADDED_VOCAB_NUM_BLOCKS=1,
        HAS_DRAFT_LOGITS=False,
        SYNTHETIC_MODE=False,
        USE_BLOCK_VERIFICATION=True,
    )
    expected = {name: cases.clone(value) for name, value in arguments.items()}
    KernelOverride(kernel, implementation)[(1,)](**expected)
    assert expected["rejected_steps_ptr"].item() == 1
    # The positive guard token is outside this request, the scalar mask must replace it with -1.
    kernel[(1,)](*(arguments[name] for name in kernel.arg_names), num_warps=1)
    if arguments["rejected_steps_ptr"].item() != 1:
        pytest.xfail("Installed Triton CPU ignores the final false scalar load mask in block verification.")
    cases.compare("block_scalar_mask", arguments, expected, "source semantics")
