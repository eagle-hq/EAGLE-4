# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""The tree path on vLLM's CPU attention backend: its cache layout, read back from the backend's own writer, and the
torch attention, row store and KV compaction against dense references and the backend's own attention."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm.v1.attention.backends.cpu_attn", reason="needs vLLM")
from vllm import _custom_ops as ops  # noqa: E402
from vllm import envs  # noqa: E402
from vllm.platforms import current_platform  # noqa: E402
from vllm.v1.attention.backend import AttentionType  # noqa: E402
from vllm.v1.attention.backends.cpu_attn import CPUAttentionBackendImpl, CPUAttentionMetadata  # noqa: E402

from eagle_harness.vllm import cpu_attention  # noqa: E402
from eagle_harness.vllm.draft_attention import tree_step_attention  # noqa: E402
from eagle_harness.vllm.draft_rows import store_rows_kv  # noqa: E402
from eagle_harness.vllm.kv_layout import check_kv_views, kv_views  # noqa: E402
from eagle_harness.vllm.round_commit import CpuKvCompactor  # noqa: E402
from eagle_harness.vllm.tree_attention_cpu import TreeCpuAttentionImpl  # noqa: E402
from eagle_harness.vllm.tree_drafter import greedy_chain  # noqa: E402
from eagle_harness.vllm.verify_layout import VerifyStage, set_stage  # noqa: E402

if not current_platform.is_cpu():
    pytest.skip("needs vLLM's CPU build", allow_module_level=True)
current_platform.import_kernels()

PAGE = 32  # the CPU backend's blocks are multiples of 32 slots
ISA = "vsx" if torch.ops._C.cpu_attn_has_isa("vsx") else "vec"
DTYPES = [torch.float16, torch.bfloat16, torch.float32]


def _write(raw, key, value, slots):
    """The backend's own cache write (``CPUAttentionBackendImpl.do_kv_cache_update``)."""
    blocks, heads, page, width = raw.shape
    ops.cpu_attn_reshape_and_cache(
        key, value, *raw.view(blocks, heads, 2 * page, width // 2).chunk(2, dim=2), slots, ISA
    )


def _layer(raw, update=CPUAttentionBackendImpl.do_kv_cache_update):
    impl = SimpleNamespace(attn_type=AttentionType.DECODER, kv_cache_dtype="auto")
    impl.do_kv_cache_update = lambda *args: update(impl, *args)
    return SimpleNamespace(
        kv_cache=raw,
        dtype=raw.dtype,
        isa=ISA,
        layer_name="layers.0.attn",
        impl=impl,
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )


def _paged(batch, positions, kv_heads, dim, dtype, gen, per_table_block=1):
    """A cache holding ``positions`` tokens of ``batch`` requests through shuffled block tables, and the same tokens
    dense: ``raw``, ``table`` (blocks of ``PAGE * per_table_block`` tokens), ``dense_k`` / ``dense_v`` ``[batch, positions, Hkv, D]``."""
    table_blocks = -(-positions // (PAGE * per_table_block))
    raw = torch.zeros((batch * table_blocks + 3) * per_table_block, kv_heads, PAGE, 2 * dim, dtype=dtype)
    table = (
        torch.randperm(batch * table_blocks + 3, generator=gen)[: batch * table_blocks].view(batch, table_blocks).int()
    )
    dense_k = torch.randn(batch, positions, kv_heads, dim, generator=gen).to(dtype)
    dense_v = torch.randn(batch, positions, kv_heads, dim, generator=gen).to(dtype)
    at = torch.arange(positions)
    for b in range(batch):
        _write(raw, dense_k[b], dense_v[b], _slots(table[b], at, PAGE * per_table_block))
    return raw, table, dense_k, dense_v


def _slots(table_row, positions, table_page):
    return table_row[positions // table_page].long() * table_page + positions % table_page


def _dense(q, keys, values, scale):
    """One row ``q`` ``[Hq, D]`` over ``keys`` / ``values`` ``[n, Hkv, D]``, in float64 with the KV heads repeated."""
    group = q.shape[0] // keys.shape[1]
    keys, values = keys.double().repeat_interleave(group, dim=1), values.double().repeat_interleave(group, dim=1)
    probs = (torch.einsum("hd,nhd->hn", q.double(), keys) * scale).softmax(-1)
    return torch.einsum("hn,nhd->hd", probs, values)


def _close(got, want):
    half = got.dtype != torch.float32
    torch.testing.assert_close(got.double(), want, rtol=2e-2 if half else 2e-5, atol=2e-2 if half else 2e-6)


def _random_tree_masks(width, gen):
    """Bit ``j`` of entry ``r``: row ``j`` is row ``r`` or one of its ancestors, in a random tree with parents first."""
    masks = [1]
    for row in range(1, width):
        masks.append(1 << row | masks[int(torch.randint(0, row, (1,), generator=gen))])
    return masks


@pytest.mark.parametrize("dtype", DTYPES)
def test_kv_views_read_what_the_backend_wrote(dtype):
    gen = torch.Generator().manual_seed(1)
    raw = torch.zeros(3, 8, PAGE, 2 * 128, dtype=dtype)
    slots = torch.tensor([2 * PAGE + 7, 1, PAGE + 3, 2 * PAGE + 2])
    key, value = torch.randn(2, 4, 8, 128, generator=gen).to(dtype)
    _write(raw, key, value, slots)
    keys, values = kv_views(raw)
    assert torch.equal(keys[slots // PAGE, slots % PAGE], key) and torch.equal(
        values[slots // PAGE, slots % PAGE], value
    )
    check_kv_views(_layer(raw))


def test_another_cache_layout_is_refused():
    def row_major(impl, layer, key, value, kv_cache, slots):  # keys of a token contiguous, as FlashAttention has them
        kv_cache.transpose(1, 2)[slots // PAGE, slots % PAGE] = torch.cat((key, value), dim=-1)

    with pytest.raises(NotImplementedError, match="does not read the KV cache"):
        check_kv_views(_layer(torch.zeros(2, 4, PAGE, 2 * 32, dtype=torch.float16), row_major))


@pytest.mark.parametrize("heads, dim", [(2, 64), (8, 128)])
def test_store_rows_kv_writes_as_the_backend_does(heads, dim):
    gen = torch.Generator().manual_seed(heads)
    rows, nblocks = 8, 6
    raw, want = (torch.zeros(nblocks, heads, PAGE, 2 * dim, dtype=torch.float16) for _ in range(2))
    qkv = torch.randn(rows, 3 * heads * dim, generator=gen).to(torch.float16)
    _, key, value = qkv.split([heads * dim] * 3, dim=-1)  # strided rows, as the draft layer's split gives them
    flat = torch.randperm(nblocks * PAGE, generator=gen)[:rows]
    store_rows_kv(*kv_views(raw), key, value, flat // PAGE, flat % PAGE)
    _write(want, key.reshape(rows, heads, dim), value.reshape(rows, heads, dim), flat)
    assert torch.equal(raw, want)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch", [1, 3])
def test_verify_attention_matches_dense_on_random_trees(dtype, batch):
    gen = torch.Generator().manual_seed(batch)
    heads, kv_heads, dim, scale = 12, 3, 32, 32**-0.5
    widths, contexts = [16, 1, 7][:batch], [PAGE + 3, PAGE - 1, 2 * PAGE][:batch]
    raw, table, dense_k, dense_v = _paged(batch, 3 * PAGE, kv_heads, dim, dtype, gen)
    starts = torch.tensor([0, *torch.tensor(widths).cumsum(0).tolist()], dtype=torch.int32)
    tokens = sum(widths)
    # strided inputs and output, with padding rows after the last request's
    q, k_new, v_new = (
        torch.randn(tokens + 3, n, 2 * dim, generator=gen).to(dtype)[..., ::2] for n in (heads, kv_heads, kv_heads)
    )
    masks = torch.ones(batch, 16, dtype=torch.int64)
    for b, width in enumerate(widths):
        masks[b, :width] = torch.tensor(_random_tree_masks(width, gen))
    storage = torch.full((tokens + 3, heads, 2 * dim), 123.0, dtype=dtype)
    out = storage[..., ::2]
    cpu_attention.verify_attention(
        q, k_new, v_new, *kv_views(raw), table, torch.tensor(contexts, dtype=torch.int32), starts, masks, scale, out
    )
    for b, width in enumerate(widths):
        for r in range(width):
            seen = int(starts[b]) + torch.tensor([j for j in range(width) if masks[b, r] >> j & 1])
            keys = torch.cat((dense_k[b, : contexts[b]], k_new[seen]))
            values = torch.cat((dense_v[b, : contexts[b]], v_new[seen]))
            _close(out[int(starts[b]) + r], _dense(q[int(starts[b]) + r], keys, values, scale))
    assert (out[tokens:] == 123).all() and (storage[..., 1::2] == 123).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("width", [1, 5, 16])
def test_a_chain_verifies_as_the_backend_attends(dtype, width):
    """A chain is a tree whose row ``r`` sees the new tokens ``0..r``: the backend's own causal attention."""
    gen = torch.Generator().manual_seed(width)
    heads, kv_heads, dim, context = 32, 8, 128, 2 * PAGE + 5
    scale = dim**-0.5
    raw, table, dense_k, dense_v = _paged(1, 3 * PAGE, kv_heads, dim, dtype, gen)
    q = torch.randn(width, heads, dim, generator=gen).to(dtype)
    k_new, v_new = dense_k[0, context : context + width], dense_v[0, context : context + width]
    starts, seq_lens = torch.tensor([0, width], dtype=torch.int32), torch.tensor([context + width], dtype=torch.int32)
    want, got = torch.empty_like(q), torch.empty_like(q)
    blocks = raw.shape[0]
    ops.cpu_attention_with_kv_cache(
        query=q,
        key_cache=raw.view(blocks, kv_heads, 2 * PAGE, dim)[:, :, :PAGE],
        value_cache=raw.view(blocks, kv_heads, 2 * PAGE, dim)[:, :, PAGE:],
        output=want,
        query_start_loc=starts,
        seq_lens=seq_lens,
        scale=scale,
        causal=True,
        alibi_slopes=None,
        sliding_window=-1,
        block_table=table,
        softcap=0,
        scheduler_metadata=ops.cpu_attn_get_scheduler_metadata(
            num_reqs=1,
            num_heads=heads,
            num_kv_heads=kv_heads,
            head_dim=dim,
            seq_lens=seq_lens,
            dtype=dtype,
            query_start_loc=starts,
            causal=True,
            sliding_window_size=-1,
            isa=ISA,
            enable_kv_split=envs.VLLM_CPU_ATTN_SPLIT_KV,
        ),
        s_aux=None,
    )
    masks = torch.tensor([[(2 << r) - 1 for r in range(width)]])
    cpu_attention.verify_attention(
        q, k_new, v_new, *kv_views(raw), table, torch.tensor([context], dtype=torch.int32), starts, masks, scale, got
    )
    _close(got, want.double())


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(
    "batch, step, window, per_table_block", [(1, 1, 0, 1), (2, 3, 0, 4), (1, 4, 19, 1), (3, 13, 0, 2), (2, 2, PAGE, 4)]
)
def test_tree_step_attention_matches_dense(dtype, batch, step, window, per_table_block):
    gen = torch.Generator().manual_seed(batch * 100 + step)
    top_k, depth, heads, kv_heads, dim, scale = 4, 14, 12, 3, 32, 32**-0.5
    table_page = PAGE * per_table_block
    committed = [PAGE + 1, 2 * PAGE + 3, 11][:batch]
    raw, table, dense_k, dense_v = _paged(batch, 3 * PAGE + top_k * depth, kv_heads, dim, dtype, gen, per_table_block)
    # every lane's path through the scratch positions past the committed tokens: a random parent lane per step
    lanes = torch.arange(top_k).expand(batch, top_k)
    paths = lanes[..., None]
    for s in range(1, step):
        parents = torch.randint(top_k, (batch, top_k), generator=gen)
        paths = torch.cat((paths.gather(1, parents[..., None].expand(-1, -1, s)), s * top_k + lanes[..., None]), dim=-1)
    positions = paths + torch.tensor(committed)[:, None, None]
    ancestors = torch.full((batch, top_k, depth), -1, dtype=torch.int32)
    for b in range(batch):
        ancestors[b, :, :step] = _slots(table[b], positions[b], table_page)
    q = torch.randn(batch * top_k, heads, 2 * dim, generator=gen).to(dtype)[..., ::2]
    got = tree_step_attention(
        q, *kv_views(raw), table, table_page, torch.tensor(committed), ancestors, scale, step=step, window=window
    )
    for b, length in enumerate(committed):
        first = max(0, length - window) if window else 0
        for lane in range(top_k):
            keys = torch.cat((dense_k[b, first:length], dense_k[b, positions[b, lane]]))
            values = torch.cat((dense_v[b, first:length], dense_v[b, positions[b, lane]]))
            _close(got[b * top_k + lane], _dense(q[b * top_k + lane], keys, values, scale))


@pytest.mark.parametrize("per_table_block", [1, 4])  # the block table's blocks are made of that many cache blocks
def test_kv_compaction_moves_accepted_rows(per_table_block):
    gen = torch.Generator().manual_seed(per_table_block)
    heads, dim, num_layers, width = 4, 8, 2, 7
    table_page = PAGE * per_table_block
    caches = [
        torch.randn(12 * per_table_block, heads, PAGE, 2 * dim, generator=gen).to(torch.float16) for _ in range(2)
    ]
    before = [tuple(view.clone() for view in kv_views(cache)) for cache in caches]
    table = torch.tensor([[3, 1, 7], [2, 5, 9]], dtype=torch.int32)  # shuffled blocks of the group
    # batch row 0 lives in state slot 1 and verified a tree; row 1 verified a chain of the same width
    path = torch.zeros(2, width, dtype=torch.int32)
    path[1, :4] = torch.tensor([0, 2, 5, 6])
    path[0] = torch.arange(width)
    context = 20 * per_table_block + 9
    starts = torch.tensor([0, width, 2 * width], dtype=torch.int32)
    CpuKvCompactor(caches, [table] * num_layers, [table_page] * num_layers).compact(
        torch.tensor([1, 0], dtype=torch.int32),
        starts,
        torch.tensor([0, width, width + 1], dtype=torch.int32),
        torch.tensor([context + width] * 2, dtype=torch.int32),
        path,
        torch.tensor([width, 4], dtype=torch.int32),
    )

    def where(token):  # (cache block, slot) of a token of batch row 0
        slot = int(_slots(table[0], torch.tensor(token), table_page))
        return slot // PAGE, slot % PAGE

    for layer in range(num_layers):
        untouched = torch.ones(12 * per_table_block, PAGE, dtype=torch.bool)
        for j, row in enumerate([0, 2, 5, 6]):
            (sb, ss), (db, ds) = where(context + row), where(context + j)
            for view, old in zip(kv_views(caches[layer]), before[layer]):
                assert torch.equal(view[db, ds], old[sb, ss])
            untouched[db, ds] = j == 0
        for view, old in zip(kv_views(caches[layer]), before[layer]):
            assert torch.equal(view[untouched], old[untouched])


def test_an_inactive_stage_is_not_verifying_on_a_cpu():
    stage = VerifyStage(2, 32, 16, torch.device("cpu"))
    stage.active = False
    assert not stage.verifying


def test_the_cpu_attention_class_takes_the_tree_path():
    gen = torch.Generator().manual_seed(7)
    heads, kv_heads, dim, width, context = 8, 2, 32, 6, PAGE + 2
    raw, table, dense_k, dense_v = _paged(1, 2 * PAGE, kv_heads, dim, torch.float16, gen)
    q, key, value = (
        torch.randn(width + 2, n, dim, generator=gen).to(torch.float16) for n in (heads, kv_heads, kv_heads)
    )
    stage = VerifyStage(1, width + 2, width, torch.device("cpu"))
    stage.masks[0] = torch.tensor(_random_tree_masks(width, gen))
    stage.context_lens[0] = context
    impl = TreeCpuAttentionImpl.__new__(TreeCpuAttentionImpl)
    impl.kv_cache_dtype, impl.scale = "auto", dim**-0.5
    metadata = CPUAttentionMetadata(
        num_actual_tokens=width,
        max_query_len=width,
        query_start_loc=torch.tensor([0, width], dtype=torch.int32),
        max_seq_len=context + width,
        seq_lens=torch.tensor([context + width], dtype=torch.int32),
        block_table=table,
        slot_mapping=torch.empty(0, dtype=torch.int64),
        scheduler_metadata=None,
    )
    out = torch.full_like(q, 123.0)
    set_stage(stage)
    try:
        assert impl.forward(torch.nn.Identity(), q, key, value, raw, metadata, out) is out
    finally:
        set_stage(None)
    for r in range(width):
        seen = torch.tensor([j for j in range(width) if stage.masks[0, r] >> j & 1])
        keys, values = torch.cat((dense_k[0, :context], key[seen])), torch.cat((dense_v[0, :context], value[seen]))
        _close(out[r], _dense(q[r], keys, values, impl.scale))
    assert (out[width:] == 123).all()


def test_greedy_chain_follows_the_first_child_of_each_row():
    # First request: rows 1 and 2 are the root's children, row 3 is row 1's child and row 4 is row 3's.
    # Second request: its path ends at row 3 (row 4 is that row's sibling), so the last chain row keeps the tree's token.
    tokens = torch.tensor([[11, 12, 13, 14], [21, 22, 23, 24]])
    parent_rows = torch.tensor([[-1, 0, 0, 1, 3], [-1, 0, 1, 2, 2]], dtype=torch.int32)
    chain, chain_parents = greedy_chain(tokens, parent_rows, depth=4)
    assert chain.tolist() == [[11, 13, 14, 14], [21, 22, 23, 24]]
    assert chain_parents.tolist() == [[-1, 0, 1, 2, 3]] * 2
    assert greedy_chain(tokens, parent_rows, depth=2)[0].tolist() == [[11, 13, 13, 14], [21, 22, 23, 24]]
