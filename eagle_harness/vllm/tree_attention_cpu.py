# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""The tree attention of :mod:`~eagle_harness.vllm.tree_attention` on vLLM's CPU attention backend.

A CPU has the one backend ``CPU_ATTN`` whatever ``--attention-backend`` says, so the plugin binds that name to
:class:`TreeCpuAttentionBackend`. Its cache is laid out as :mod:`~eagle_harness.vllm.kv_layout` says, and the verify
rows attend in torch (:mod:`~eagle_harness.vllm.cpu_attention`).
"""

from __future__ import annotations

import torch

from vllm.utils.torch_utils import is_quantized_kv_cache
from vllm.v1.attention.backends.cpu_attn import CPUAttentionBackend, CPUAttentionBackendImpl, CPUAttentionMetadata

from eagle_harness.vllm.cpu_attention import verify_attention
from eagle_harness.vllm.kv_layout import kv_views
from eagle_harness.vllm.tree_attention import TreeAttentionImpl


class TreeCpuAttentionImpl(TreeAttentionImpl, CPUAttentionBackendImpl):
    def _forward_tree(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: CPUAttentionMetadata,
        output: torch.Tensor,
        masks: torch.Tensor,
        context_lens: torch.Tensor,
    ) -> torch.Tensor:
        if is_quantized_kv_cache(self.kv_cache_dtype):
            raise NotImplementedError("tree verify needs an unquantized KV cache")
        tokens = attn_metadata.num_actual_tokens
        num_reqs = attn_metadata.query_start_loc.shape[0] - 1
        verify_attention(
            query[:tokens],
            key[:tokens],
            value[:tokens],
            *kv_views(kv_cache),
            attn_metadata.block_table,
            context_lens[:num_reqs],
            attn_metadata.query_start_loc,
            masks,
            self.scale,
            output,
        )
        return output


class TreeCpuAttentionBackend(CPUAttentionBackend):
    @staticmethod
    def get_impl_cls() -> type[TreeCpuAttentionImpl]:
        return TreeCpuAttentionImpl
