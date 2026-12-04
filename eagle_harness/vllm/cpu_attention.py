# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""The two attentions of a tree round on CPU tensors, in torch.

vLLM's CPU backend keeps a cache's keys strided (:mod:`~eagle_harness.vllm.kv_layout`), which the Triton kernels of
:mod:`~eagle_harness.vllm.verify_attention` and :mod:`~eagle_harness.kernels.row_attention` do not read, and a CPU
runs their ``tl.dot`` without BLAS. Here a request's committed keys and values are gathered by whole cache blocks and
cast to fp32 once, the few keys a row sees besides (the new tokens, or its draft ancestors) are appended, and all the
rows of all the query heads of a KV head take one softmax over both, through two matmuls.
"""

from __future__ import annotations

import torch


def _request_kv(
    keys: torch.Tensor, values: torch.Tensor, table_row: torch.Tensor, table_page: int, first: int, end: int, extra: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fp32 keys, transposed, ``[Hkv, D, end - first + extra]`` and values ``[Hkv, end - first + extra, D]`` of a
    request: its positions ``[first, end)`` filled from the cache, the last ``extra`` left to the caller.

    ``keys`` / ``values``: ``[blocks, page, Hkv, D]`` views; position ``p`` is slot
    ``table_row[p // table_page] * table_page + p % table_page`` of the cache as one run of slots. Whole blocks are
    gathered, block-major: a gather along another dimension of these views costs as much as the whole cache.
    """
    page, kv_heads, dim = keys.shape[1:]
    per_table_block = table_page // page
    cache_blocks = torch.arange(first // page, -(-end // page), device=keys.device)
    blocks = table_row[cache_blocks // per_table_block].long() * per_table_block + cache_blocks % per_table_block
    slots = blocks.shape[0] * page
    kt = torch.empty(kv_heads, dim, slots + extra, dtype=torch.float32, device=keys.device)
    v = torch.empty(kv_heads, slots + extra, dim, dtype=torch.float32, device=keys.device)
    kt[:, :, :slots].unflatten(2, (-1, page)).copy_(keys.permute(0, 2, 3, 1)[blocks].permute(1, 2, 0, 3))
    v[:, :slots].unflatten(1, (-1, page)).copy_(values.transpose(1, 2)[blocks].transpose(0, 1))
    skip, stop = first % page, first % page + end - first + extra
    return kt[:, :, skip:stop], v[:, skip:stop]


def _attend(q: torch.Tensor, kt: torch.Tensor, v: torch.Tensor, visible: torch.Tensor, scale: float) -> torch.Tensor:
    """``softmax(scale * q k^T) v`` of ``q`` ``[rows, Hq, D]`` in fp32: every row sees all of ``kt`` / ``v`` but their
    last ``visible.shape[1]`` keys, of which row ``r`` sees those of ``visible[r]``."""
    rows, heads, dim = q.shape
    kv_heads, extra = kt.shape[0], visible.shape[1]
    group = heads // kv_heads  # consecutive query heads of one KV head
    grouped = q.unflatten(1, (kv_heads, group)).permute(1, 2, 0, 3).reshape(kv_heads, group * rows, dim)
    scores = torch.bmm(grouped.float() * scale, kt)
    scores[:, :, scores.shape[2] - extra :].unflatten(1, (group, rows)).masked_fill_(~visible, float("-inf"))
    out = torch.bmm(torch.softmax(scores, dim=-1), v)
    return out.unflatten(1, (group, rows)).permute(2, 0, 1, 3).reshape(rows, heads, dim)


def verify_attention(
    q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    masks: torch.Tensor,
    scale: float,
    out: torch.Tensor,
) -> torch.Tensor:
    """:func:`eagle_harness.vllm.verify_attention.verify_attention` on CPU tensors."""
    starts = query_start_loc.tolist()
    for request, context in enumerate(context_lens.tolist()):
        first, end = starts[request], starts[request + 1]
        rows = end - first
        kt, v = _request_kv(key_cache, value_cache, block_table[request], key_cache.shape[1], 0, context, rows)
        kt[:, :, context:] = k_new[first:end].permute(1, 2, 0)
        v[:, context:] = v_new[first:end].transpose(0, 1)
        new = torch.arange(rows, device=q.device)
        visible = (masks[request, :rows, None] >> new & 1).bool()  # row r sees new token j
        out[first:end] = _attend(q[first:end], kt, v, visible, scale)
    return out


def tree_step_attention(
    q: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    block_table: torch.Tensor,
    table_block: int,
    committed: torch.Tensor,
    ancestors: torch.Tensor,
    scale: float,
    *,
    step: int,
    window: int,
) -> torch.Tensor:
    """:func:`eagle_harness.vllm.draft_attention.tree_step_attention` on CPU tensors."""
    top_k = ancestors.shape[1]
    page, kv_heads = keys.shape[1], keys.shape[2]
    out = torch.empty_like(q)
    heads = torch.arange(kv_heads, device=q.device)[:, None]
    own = torch.eye(top_k, dtype=torch.bool, device=q.device).repeat_interleave(step, dim=1)  # a row's own ancestors
    for request, length in enumerate(committed.tolist()):
        first = max(0, length - window) if window > 0 else 0
        kt, v = _request_kv(keys, values, block_table[request], table_block, first, length, top_k * step)
        slots = ancestors[request, :, :step].reshape(-1).long()  # flat slots of the cache, lane-major
        kt[:, :, length - first :] = keys[slots // page, slots % page, heads].transpose(1, 2)
        v[:, length - first :] = values[slots // page, slots % page, heads]
        rows = slice(request * top_k, (request + 1) * top_k)
        out[rows] = _attend(q[rows], kt, v, own, scale)
    return out
