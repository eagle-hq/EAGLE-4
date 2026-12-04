# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""vLLM plugin entry point (group ``vllm.general_plugins``, see pyproject.toml).

vLLM calls :func:`register` in every process (API server, engine core, workers)
before it resolves the speculative config. It registers the ``eagle_harness``
speculative method, the EAGLE-4 draft architecture and the tree attention backend (``CUSTOM``, on a CPU
``CPU_ATTN``) through vLLM's public registries. On a host without a usable Triton it also registers torch kernels
for Model Runner V2 and sets two attributes of vLLM for them (:mod:`~eagle_harness.vllm.runner_kernels`); on every
other host it patches nothing.

On a vLLM that lacks a hook (:func:`eagle_harness.vllm.adapter.missing_hooks`, including the speculative-method
registry of branch ``eagle-hooks``) it registers nothing and logs an error with the vLLM version, the missing hooks
and the fix (:mod:`eagle_harness.compat`); it never raises, so installing this package can never break a vLLM install.
"""

from __future__ import annotations

import logging

from eagle_harness.vllm.config import METHOD_NAME

logger = logging.getLogger(__name__)

SPECULATOR = "eagle_harness.vllm.speculator:HarnessSpeculator"
GDN_TREE_VERIFY = "eagle_harness.vllm.gdn_tree_verify:create_extension"
TREE_ATTENTION = "eagle_harness.vllm.tree_attention.TreeFlashAttentionBackend"
TREE_ATTENTION_CPU = "eagle_harness.vllm.tree_attention_cpu.TreeCpuAttentionBackend"
DRAFT_ARCHITECTURE = "LlamaForCausalLMEagle4"
DRAFT_MODEL = "eagle_harness.vllm.models:LlamaForCausalLMEagle4"


def register() -> bool:
    """Register the method and the draft model (idempotent). False if vLLM lacks the hooks."""
    from eagle_harness.compat import check_for_registration

    _log_through_vllm()
    if not check_for_registration("vllm"):
        return False

    from eagle_harness.vllm.runner_kernels import register as register_runner_kernels

    register_runner_kernels()

    from vllm.v1.spec_decode.registry import SpeculativeMethodSpec, register_speculative_method

    from eagle_harness.vllm.config import configure_speculative_config, num_lookahead_tokens

    register_speculative_method(
        METHOD_NAME,
        SpeculativeMethodSpec(
            speculator_cls=SPECULATOR,
            configure=configure_speculative_config,
            uses_target_hidden_states=True,
            uses_aux_hidden_states=True,
            num_lookahead_tokens=num_lookahead_tokens,
            linear_attn_verify_extension=GDN_TREE_VERIFY,
            **_async_scheduling_opt_in(SpeculativeMethodSpec),
        ),
    )

    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    register_backend(AttentionBackendEnum.CUSTOM, TREE_ATTENTION)  # ``--attention-backend CUSTOM``
    register_backend(AttentionBackendEnum.CPU_ATTN, TREE_ATTENTION_CPU)  # the one backend of a CPU, whatever the flag

    from vllm.model_executor.models.registry import ModelRegistry

    if DRAFT_ARCHITECTURE not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(DRAFT_ARCHITECTURE, DRAFT_MODEL)
    if "Eagle3ForHarness" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model("Eagle3ForHarness", "eagle_harness.vllm.eagle3:Eagle3ForHarness")
    logger.info("eagle-harness: registered speculative method %s and draft %s", METHOD_NAME, DRAFT_ARCHITECTURE)
    return True


def _async_scheduling_opt_in(spec_cls: type) -> dict:
    """The 0.1.0 release engine runs a registered method with async scheduling only when the spec opts in; later
    engines dropped the field (async scheduling no longer depends on the method). A round is device-only: no host
    read between verify and the next drafts."""
    if "supports_async_scheduling" in getattr(spec_cls, "__dataclass_fields__", {}):
        return {"supports_async_scheduling": True}
    return {}


class _ThroughVllm(logging.Handler):
    """Hands each package record to vLLM's ``vllm`` logger, judged by that logger's level and handlers as they are
    when the record is made."""

    def emit(self, record: logging.LogRecord) -> None:
        engine = logging.getLogger("vllm")
        if engine.isEnabledFor(record.levelno):
            engine.handle(record)


def _log_through_vllm() -> None:
    """The package's loggers write where vLLM's do. vLLM configures only its own ``vllm`` logger, which does not
    propagate, and its CLI loads plugins before it configures logging: handlers copied at registration would be none,
    and the package's INFO records would stay below root's WARNING. So the records go to that logger when they are
    made, and its level is the gate."""
    ours = logging.getLogger("eagle_harness")
    if ours.handlers:  # bridged already, or configured by the user
        return
    ours.addHandler(_ThroughVllm())
    if ours.level == logging.NOTSET:
        ours.setLevel(logging.DEBUG)
    ours.propagate = False
