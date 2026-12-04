# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""Run small V2 rounds on the unchanged engine with no Triton backend."""

# Imports follow backend removal and registration deliberately.
# ruff: noqa: E402

import sys
from types import SimpleNamespace

import numpy as np
import triton
from triton.backends import backends

backends.pop("cpu", None)


def forbidden(*args, **kwargs):
    raise AssertionError("A real Triton launch reached the CPU round.")


triton.runtime.jit.JITFunction.run = forbidden
triton.runtime.jit.JITFunction.warmup = forbidden

from eagle_harness.vllm.runner_kernels import register

register()

VOCAB_SIZE = 257
THREADS = 1
import torch
from vllm.triton_utils import HAS_TRITON

assert not HAS_TRITON

torch.set_num_threads(THREADS)
torch.set_num_interop_threads(1)
CPU = torch.device("cpu")

import vllm.v1.worker.cpu.shm  # noqa: F401, registers the CPU shared-memory custom operators.

from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers, expand_idx_mapping
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
from vllm.sampling_params import SamplingParams
from vllm.triton_utils.dispatcher import KernelOverride

seen = set()
original_launch = KernelOverride._launch


def recorded_launch(self, *args, **kwargs):
    seen.add(self.__module__ + "." + self.__name__)
    return original_launch(self, *args, **kwargs)


KernelOverride._launch = recorded_launch

n, d, length = 5, 5, 96
state = RequestState(n, length, n * (d + 1), d, VOCAB_SIZE, CPU)
sampler = Sampler(
    SimpleNamespace(reasoning_config=None),
    n,
    VOCAB_SIZE,
    CPU,
    state,
    num_speculative_tokens=d,
)
buffers = InputBuffers(n, n * (d + 1), CPU)
batch = InputBatch.make_dummy(n, n, buffers)
generator = torch.Generator().manual_seed(20261203)
values = torch.randn(n, VOCAB_SIZE, generator=generator)
result = sampler(values, batch)
assert result.sampled_token_ids.shape == (n, 1)
assert torch.equal(result.sampled_token_ids[:, 0], values.argmax(dim=-1))
print("PASS dummy sampler with HAS_TRITON=False", flush=True)

for i in range(n):
    state.add_request(str(i), 3, [1, 2, 3], 3, 40)
state.apply_staged_writes()
parameters = [
    SamplingParams(temperature=0),
    SamplingParams(temperature=0.6, top_p=0.9, seed=1),
    SamplingParams(temperature=0, repetition_penalty=1.2),
    SamplingParams(
        temperature=0.6,
        top_p=0.9,
        seed=3,
        frequency_penalty=0.35,
        presence_penalty=-0.2,
    ),
    SamplingParams(temperature=0.9, top_k=50, min_p=0.1, seed=4),
]
if "--greedy" in sys.argv:
    parameters = [SamplingParams(temperature=0) for _ in range(n)]
for i, params in enumerate(parameters):
    sampler.add_request(i, params)
sampler.apply_staged_writes()
print("PASS staged writes and penalty initialization", flush=True)
plain = sampler(torch.randn(n, VOCAB_SIZE, generator=generator), batch)
assert plain.sampled_token_ids.shape == (n, 1)
assert bool(((plain.sampled_token_ids >= 0) & (plain.sampled_token_ids < VOCAB_SIZE)).all())
print("PASS plain decoding with request sampling parameters", flush=True)

batch = InputBatch.make_dummy(n, n * (d + 1), buffers)
cu = torch.arange(n + 1, dtype=torch.int32) * (d + 1)
batch.cu_num_logits = cu
batch.cu_num_logits_np = cu.numpy()
batch.logits_indices = torch.arange(n * (d + 1), dtype=torch.int64)
batch.expanded_idx_mapping, batch.expanded_local_pos = expand_idx_mapping(batch.idx_mapping, n * (d + 1), cu, d + 1)
batch.positions.copy_(batch.expanded_local_pos + 3)
batch.input_ids.random_(0, 32, generator=generator)
batch.num_draft_tokens = n * d
batch.num_draft_tokens_per_req = np.full(n, d, dtype=np.int32)
batch.has_prefill = False
batch.has_structured_output_reqs = False
from vllm.v1.worker.gpu import input_batch as inputs
from vllm.v1.worker.gpu.block_table import BlockTables

inputs.prepare_prefill_inputs(
    batch.input_ids,
    state.next_prefill_tokens,
    batch.idx_mapping,
    batch.query_start_loc,
    state.all_token_ids.gpu,
    state.prefill_len.gpu,
    state.num_computed_tokens.gpu,
)
inputs.prepare_pos_seq_lens(
    batch.idx_mapping,
    batch.query_start_loc,
    state.num_computed_tokens.gpu,
    batch.positions,
    buffers.seq_lens,
)
last = torch.full((n,), 5, dtype=torch.int64)
drafts = torch.randint(32, VOCAB_SIZE, (n, d), generator=generator, dtype=torch.int32)
batch.logits_indices = inputs.combine_sampled_and_draft_tokens(
    batch.input_ids,
    batch.idx_mapping,
    last,
    batch.query_start_loc,
    batch.seq_lens,
    state.prefill_len.gpu,
    drafts,
    cu,
    n * (d + 1),
)
assert torch.equal(batch.input_ids.reshape(n, d + 1)[:, 1:], drafts)
tables = BlockTables([4, 8], n + 2, n * (d + 1) + 3, [32, 16], CPU)
for req in range(n):
    tables.append_block_ids(req, ([req * 32 + j for j in range(24)], [req * 16 + j for j in range(12)]), True)
tables.apply_staged_writes()
for table in tables.input_block_tables:
    table.fill_(77)
gathered = tables.gather_block_tables(batch.idx_mapping, n + 1)
for group, table in enumerate(gathered):
    valid_columns = 24 if group == 0 else 12
    assert torch.equal(table[:n, :valid_columns], tables.block_tables[group].gpu[:n, :valid_columns])
    assert bool((table[:n, valid_columns:] == 77).all())
    assert bool((table[n:] == 0).all())
slots = tables.compute_slot_mappings(batch.idx_mapping, batch.query_start_loc, batch.positions, n * (d + 1) + 3)
assert bool((slots[:, -3:] == -1).all())
print("PASS input preparation, raw pointer block tables and slot mappings", flush=True)

spec_config = SimpleNamespace(
    num_speculative_tokens=d,
    enable_adaptive_verification=False,
    rejection_sample_method="standard",
)
reject = RejectionSampler(sampler, spec_config, CPU)
values = torch.randn(n * (d + 1), VOCAB_SIZE, generator=generator)
result = reject(values, batch)
assert result.sampled_token_ids.shape == (n, d + 1)
assert bool(((result.num_sampled >= 1) & (result.num_sampled <= d + 1)).all())
print("PASS chain verification with temperature, top-p and penalties", flush=True)

from eagle_harness.vllm.tree_accept import TreeRejectionSampler
from eagle_harness.vllm.verify_layout import TreeStore, VerifyStage

store = TreeStore(n, d + 1, CPU)
stage = VerifyStage(n, n * (d + 1), d + 1, CPU)
stage.slot_parents[:, 0] = -1
stage.slot_depths[:, 0] = 0
for column in range(1, d + 1):
    parent = (column - 1) // 2
    stage.slot_parents[:, column] = parent
    stage.slot_depths[:, column] = stage.slot_depths[:, parent] + 1
for i in range(n):
    sampler.add_request(i, SamplingParams(temperature=0 if "--greedy" in sys.argv else 0.6, top_p=0.9, seed=i))
sampler.apply_staged_writes()
tree = TreeRejectionSampler(sampler, spec_config, CPU, store, stage)
result = tree(values.clone(), batch)
assert bool((result.num_sampled >= 1).all())
print("PASS tree verification with temperature and top-p", flush=True)


from vllm.v1.worker.gpu.structured_outputs import _apply_grammar_bitmask_kernel

bitmask = torch.full((n * (d + 1), (VOCAB_SIZE + 31) // 32), -1, dtype=torch.int32)
bitmask[:, 0] = 0
_apply_grammar_bitmask_kernel[(n * (d + 1), (VOCAB_SIZE + 8191) // 8192)](
    values,
    values.stride(0),
    torch.arange(n * (d + 1), dtype=torch.int32),
    cu,
    bitmask,
    bitmask.stride(0),
    VOCAB_SIZE,
    MASK_STRIDE=d + 1,
    BLOCK_SIZE=8192,
)
assert bool(torch.isneginf(values[:, :32]).all())

from vllm.v1.worker.gpu.spec_decode.target_dependent_ar import speculator as draft

sampled = reject(values.clone(), batch)
draft_buffers = InputBuffers(n + 2, n * (d + 1) + 3, CPU)
indices = torch.full((n + 2,), -1, dtype=torch.int64)
step = torch.tensor(4, dtype=torch.int32)
draft.prepare_prefill_inputs(
    indices,
    step,
    draft_buffers,
    batch,
    sampled.num_sampled,
    sampled.num_rejected,
    last,
    state.next_prefill_tokens,
    n + 2,
)
assert int(step) == 0
assert bool((indices[n:] == 0).all())
source_positions = torch.arange(n, dtype=torch.int64)
draft.prepare_decode_inputs(
    drafts[:, 0],
    batch.seq_lens,
    sampled.num_rejected,
    draft_buffers,
    source_positions,
    length,
    n + 2,
)
assert torch.equal(draft_buffers.input_ids[:n], drafts[:, 0])
assert bool((draft_buffers.seq_lens[n:] == 0).all())
output = torch.full((n + 2, d), -1, dtype=torch.int64)
hidden = torch.randn(n, 7, generator=generator)
next_hidden = torch.zeros(n + 2, 7)
for index in range(d):
    step.fill_(index)
    draft.update_draft_inputs(
        drafts[:, index],
        step,
        hidden,
        output,
        next_hidden,
        draft_buffers,
        source_positions,
        n,
        length,
        d,
    )
assert torch.equal(output[:n], drafts.long())
assert torch.equal(next_hidden[:n], hidden)

before = state.num_computed_tokens.gpu.clone()
inputs.post_update(
    batch.idx_mapping,
    state.num_computed_tokens.gpu,
    state.last_sampled_tokens,
    None,
    sampled.sampled_token_ids,
    sampled.num_sampled,
    sampled.num_rejected,
    batch.query_start_loc,
    state.all_token_ids.gpu,
    state.total_len.gpu,
)
assert torch.equal(state.num_computed_tokens.gpu[:n] - before[:n], d + 1 - sampled.num_rejected)
inputs.post_update_num_computed_tokens(batch.idx_mapping, state.num_computed_tokens.gpu, batch.query_start_loc)
assert torch.equal(state.num_computed_tokens.gpu[:n] - before[:n], 2 * (d + 1) - sampled.num_rejected)
print("PASS grammar, draft prefill and decode loop, post update", flush=True)

from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.v1.sample.ops.topk_topp_sampler import register_top_k_top_p_warmups

warmups = JitWarmupRegistry(SimpleNamespace())
with warmups.activate():
    register_top_k_top_p_warmups()
assert len(warmups) == 0
warmups.warmup()
assert not HAS_TRITON
print("PASS no JIT warmup registrations", flush=True)
print("PASS", len(seen), "distinct registered launches, no weights or server", flush=True)
