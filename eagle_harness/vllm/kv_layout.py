# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""Where an attention backend keeps the key and the value of a token in a layer's KV cache.

The cache is ``[blocks, heads, slots, 2 * D]`` on every backend. FlashAttention keeps a token's key and value side by
side in the last dimension. vLLM's CPU backend, the only one a CPU cache has (``vllm/platforms/cpu.py``), gives the
first half of a block and head to its keys and the second to its values, and writes the keys column-major: the ``D``
elements of a key lie ``slots`` apart (``reshape_and_cache`` of ``csrc/cpu/cpu_attn_vec.hpp`` and ``cpu_attn_vsx.hpp``).
"""

from __future__ import annotations

import torch


def kv_views(kv_cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``(keys, values)`` of a layer's KV cache, ``[blocks, slots, heads, ...]``: one packed view of width ``2 * D``
    and no values where K and V are side by side, a view of width ``D`` each on a CPU, the keys' last dimension
    strided."""
    if kv_cache.device.type != "cpu":
        return kv_cache.transpose(1, 2), None
    blocks, heads, slots, width = kv_cache.shape
    halves = kv_cache.view(blocks, heads, 2, slots * width // 2)
    keys = halves[:, :, 0].view(blocks, heads, width // 2, slots).permute(0, 3, 1, 2)
    values = halves[:, :, 1].view(blocks, heads, slots, width // 2).transpose(1, 2)
    return keys, values


def check_kv_views(layer: torch.nn.Module) -> None:
    """Refuses a CPU attention layer whose cache :func:`kv_views` does not read as its backend writes it (an AMX or a
    quantized cache): one token goes through the backend's own writer into a cache of one block and is read back."""
    cache = torch.zeros_like(layer.kv_cache[:1])
    _, heads, slots, width = cache.shape
    key, value = (torch.arange(heads * width) % 251).to(layer.dtype).view(2, 1, heads, width // 2)
    slot = slots - 1
    layer.impl.do_kv_cache_update(layer, key, value, cache, torch.tensor([slot]))
    keys, values = kv_views(cache)
    if not (torch.equal(keys[0, slot], key[0]) and torch.equal(values[0, slot], value[0])):
        raise NotImplementedError(
            f"the tree path does not read the KV cache of {layer.layer_name}"
            f" (CPU attention ISA {layer.isa!r}, cache {cache.dtype})"
        )
