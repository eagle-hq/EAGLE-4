# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""When the torch kernels of Model Runner V2 register, and rounds of the engine on them without a Triton backend."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("vllm.triton_utils.dispatcher", reason="needs a vLLM with the kernel registry")

from vllm.platforms import current_platform  # noqa: E402


@pytest.mark.skipif(not current_platform.is_cpu(), reason="needs vLLM's CPU build")
@pytest.mark.parametrize("greedy", [False, True])
def test_rounds_without_a_backend(greedy):
    """Plain decoding, chain verification and tree verification on the registered kernels, in a process of its own."""
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("runner_kernels_no_backend.py"))]
        + (["--greedy"] if greedy else []),
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "distinct registered launches, no weights or server" in result.stdout


def test_registration_with_backend(monkeypatch):
    import vllm.triton_utils as triton_utils
    from vllm.triton_utils import dispatcher

    from eagle_harness.vllm.runner_kernels import register

    def forbidden(_):
        raise AssertionError("Registration must leave a usable backend unchanged.")

    monkeypatch.setattr(triton_utils, "HAS_TRITON", True)
    monkeypatch.setattr(dispatcher, "register_kernels", forbidden)
    register()


def test_registration_without_the_triton_package(monkeypatch):
    import vllm.config.vllm as engine_config
    import vllm.triton_utils as triton_utils

    from eagle_harness.vllm.runner_kernels import register

    monkeypatch.setattr(triton_utils, "HAS_TRITON", False)
    monkeypatch.setitem(sys.modules, "triton", None)
    runner_v2_allowed = engine_config.HAS_TRITON
    register()
    assert engine_config.HAS_TRITON is runner_v2_allowed
