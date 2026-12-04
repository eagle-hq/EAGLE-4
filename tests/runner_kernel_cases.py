# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""Random launch arguments for the kernels of Model Runner V2 and the comparison of a kernel with its stand-in.

:func:`twin` launches a Triton kernel of vLLM and the torch function registered for it on equal arguments, and
:func:`compare` checks what the two wrote.
"""

import enum
import importlib
import inspect
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from vllm.triton_utils.dispatcher import KernelOverride
from vllm.v1.worker.gpu.sample.gumbel import murmur3_hash32, murmur3_uniform32, murmur3_uniform64, tl_rand32

from eagle_harness.vllm.runner_kernels import counter_random as rng
from eagle_harness.vllm.runner_kernels.constants import BIT_WORD, DRAFT_NOISE_SALT, NEG_INF

VOCAB_SIZE = 2053
REQUEST_COUNTS = (1, 2, 3, 5)
DRAFT_COUNTS = (1, 2, 5)
COPY_BLOCK = 1024
GUMBEL_BLOCK = 1024
VOCAB_BLOCK = 8192
SENTINEL = -777
TEST_SEED = 20261203


class CaseGroup(str, enum.Enum):
    STRUCTURE = "structure"
    SAMPLING = "sampling"
    METRICS = "metrics"


class SamplingMode(str, enum.Enum):
    GREEDY = "greedy"
    SAMPLED = "sampled"
    MIXED = "mixed"


SOURCES = {
    "_prepare_prefill_inputs_reference@input_batch": ["v1/worker/gpu/input_batch.py", "_prepare_prefill_inputs_kernel"],
    "_prepare_pos_seq_lens_reference@input_batch": ["v1/worker/gpu/input_batch.py", "_prepare_pos_seq_lens_kernel"],
    "_combine_sampled_and_draft_tokens_reference@input_batch": [
        "v1/worker/gpu/input_batch.py",
        "_combine_sampled_and_draft_tokens_kernel",
    ],
    "_get_num_sampled_and_rejected_reference@input_batch": [
        "v1/worker/gpu/input_batch.py",
        "_get_num_sampled_and_rejected_kernel",
    ],
    "_post_update_reference@input_batch": ["v1/worker/gpu/input_batch.py", "_post_update_kernel"],
    "_post_update_num_computed_tokens_reference@input_batch": [
        "v1/worker/gpu/input_batch.py",
        "_post_update_num_computed_tokens_kernel",
    ],
    "_expand_idx_mapping_reference@input_batch": ["v1/worker/gpu/input_batch.py", "_expand_idx_mapping_kernel"],
    "_prepare_prefill_inputs_reference@draft_inputs": [
        "v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py",
        "_prepare_prefill_inputs_kernel",
    ],
    "_prepare_decode_inputs_reference@draft_inputs": [
        "v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py",
        "_prepare_decode_inputs_kernel",
    ],
    "_update_draft_inputs_reference@draft_inputs": [
        "v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py",
        "_update_draft_inputs_kernel",
    ],
    "_apply_write_reference@buffer_utils": ["v1/worker/gpu/buffer_utils.py", "_apply_write_kernel"],
    "_gather_block_tables_reference@block_table": ["v1/worker/gpu/block_table.py", "_gather_block_tables_kernel"],
    "_compute_slot_mappings_reference@block_table": ["v1/worker/gpu/block_table.py", "_compute_slot_mappings_kernel"],
    "_gather_draft_sampled_reference@gather": [
        "v1/worker/gpu/spec_decode/rejection_sampler.py",
        "_gather_draft_sampled_kernel",
    ],
    "_temperature_reference@gumbel": ["v1/worker/gpu/sample/gumbel.py", "_temperature_kernel"],
    "_gumbel_sample_reference@gumbel": ["v1/worker/gpu/sample/gumbel.py", "_gumbel_sample_kernel"],
    "_penalties_reference@penalties": ["v1/worker/gpu/sample/penalties.py", "_penalties_kernel"],
    "_bincount_reference@penalties": ["v1/worker/gpu/sample/penalties.py", "_bincount_kernel"],
    "_apply_grammar_bitmask_reference@structured_outputs": [
        "v1/worker/gpu/structured_outputs.py",
        "_apply_grammar_bitmask_kernel",
    ],
    "_min_p_reference@min_p": ["v1/worker/gpu/sample/min_p.py", "_min_p_kernel"],
    "_bias_reference@logit_bias": ["v1/worker/gpu/sample/logit_bias.py", "_bias_kernel"],
    "_bad_words_reference@bad_words": ["v1/worker/gpu/sample/bad_words.py", "_bad_words_kernel"],
    "_num_nans_reference@metrics": ["v1/worker/gpu/metrics/logits.py", "_num_nans_kernel"],
    "_compute_local_logits_stats_reference@rejection": [
        "v1/worker/gpu/spec_decode/rejection_sampler_utils.py",
        "_compute_local_logits_stats_kernel",
    ],
    "_compute_cumulative_log_p_reference@rejection": [
        "v1/worker/gpu/spec_decode/rejection_sampler_utils.py",
        "_compute_cumulative_log_p_kernel",
    ],
    "_compute_local_residual_mass_reference@rejection": [
        "v1/worker/gpu/spec_decode/rejection_sampler_utils.py",
        "_compute_local_residual_mass_kernel",
    ],
    "_rejection_reference@rejection": ["v1/worker/gpu/spec_decode/rejection_sampler_utils.py", "_rejection_kernel"],
    "_resample_reference@rejection": ["v1/worker/gpu/spec_decode/rejection_sampler_utils.py", "_resample_kernel"],
    "_insert_resampled_reference@rejection": [
        "v1/worker/gpu/spec_decode/rejection_sampler_utils.py",
        "_insert_resampled_kernel",
    ],
}

RESULTS = {}
GENERATOR = torch.Generator().manual_seed(TEST_SEED)


def compare(key, actual, expected, case):
    RESULTS[key] = RESULTS.get(key, 0) + 1
    for name, value in actual.items():
        other = expected[name]
        pairs = zip(value.tensors, other.tensors) if isinstance(value, PointerTable) else [(value, other)]
        for left, right in pairs:
            if not isinstance(left, torch.Tensor):
                continue
            if (
                left.is_floating_point()
                and "mode=greedy" not in case
                and key.endswith(("@gumbel", "@rejection", "@penalties", "@acceptance", "@sampling_aux"))
            ):
                torch.testing.assert_close(
                    left, right, rtol=2e-6, atol=2e-6, equal_nan=True, msg=lambda msg: f"{key} {name} {case}\n{msg}"
                )
            else:
                assert bit_difference(left, right) == 0, f"{key} {name} {case}"


def twin(module, kernel, arguments, grid, case, num_warps=4, original=None):
    key = kernel.removesuffix("_kernel") + "_reference@" + module
    path, name = SOURCES[key]
    implementation = getattr(importlib.import_module("eagle_harness.vllm.runner_kernels." + module), kernel)
    if original is None:
        original = getattr(importlib.import_module("vllm." + path.removesuffix(".py").replace("/", ".")), name)
    native = {name: clone(value) for name, value in arguments.items()}
    expected = {name: clone(value) for name, value in arguments.items()}

    def pointers(values):
        return {
            name: torch.tensor([t.data_ptr() for t in value.tensors], dtype=torch.uint64)
            if isinstance(value, PointerTable)
            else value
            for name, value in values.items()
        }

    native_args = pointers(native)
    override_args = pointers(expected)
    # Follow the engine's positional launches and retain their constexpr keywords.
    names = original.arg_names
    print(kernel, case, flush=True)
    original[grid](*(native_args[name] for name in names), num_warps=num_warps)
    metadata = {"num_warps": num_warps} if "num_warps" in inspect.signature(implementation).parameters else {}
    KernelOverride(original, implementation)[grid](*(override_args[name] for name in names), **metadata)
    compare(key, native, expected, case)
    return native, expected


@dataclass
class PointerTable:
    tensors: list


def clone(value):
    if isinstance(value, torch.Tensor):
        result = torch.empty_strided(value.shape, value.stride(), dtype=value.dtype)
        return result.copy_(value)
    if isinstance(value, PointerTable):
        return PointerTable([clone(tensor) for tensor in value.tensors])
    return value


def bit_difference(a, b):
    aa, bb = a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8)
    width = a.element_size()
    return int((aa.reshape(-1, width) != bb.reshape(-1, width)).any(dim=1).sum())


def ints(shape, high=VOCAB_SIZE, dtype=torch.int32):
    return torch.randint(0, high, shape, dtype=dtype, generator=GENERATOR)


def full(shape, dtype=torch.int32):
    return torch.full(shape, SENTINEL, dtype=dtype)


def logits(shape, dtype=torch.float32):
    return torch.randn(shape, dtype=dtype, generator=GENERATOR)


def layout(n, d):
    width = d + 1
    mapping = torch.arange(n - 1, -1, -1, dtype=torch.int32)
    cumulative = torch.arange(n + 1, dtype=torch.int32) * width
    expanded = mapping.repeat_interleave(width)
    local = torch.arange(width, dtype=torch.int32).repeat(n)
    return mapping, cumulative, expanded, local


def structure():
    for n in REQUEST_COUNTS:
        for d in DRAFT_COUNTS:
            tag = f"requests={n} drafts={d}"
            mapping, cu, expanded, local = layout(n, d)
            capacity, width, tokens = n + 2, d + 1, n * (d + 1)
            computed = torch.arange(capacity, dtype=torch.int32) + 24
            prefill = computed + width
            prefill[0] = 4
            if n > 1:
                prefill[1] += 2
            all_tokens = ints((capacity, 96))
            seq = computed[mapping.long()] + width
            twin(
                "input_batch",
                "_prepare_prefill_inputs_kernel",
                dict(
                    input_ids_ptr=full((tokens + 3,)),
                    next_prefill_tokens_ptr=full((width, capacity)),
                    next_prefill_tokens_stride=capacity,
                    num_lookahead=width,
                    idx_mapping_ptr=mapping,
                    query_start_loc_ptr=cu,
                    all_token_ids_ptr=all_tokens,
                    all_token_ids_stride=96,
                    prefill_lens_ptr=prefill,
                    num_computed_tokens_ptr=computed,
                    BLOCK_SIZE=COPY_BLOCK,
                    LOOKAHEAD_BLOCK=triton.next_power_of_2(width),
                ),
                (n,),
                tag,
            )
            twin(
                "input_batch",
                "_prepare_pos_seq_lens_kernel",
                dict(
                    pos_ptr=full((tokens + 3,), torch.int64),
                    seq_lens_ptr=full((capacity,)),
                    idx_mapping_ptr=mapping,
                    query_start_loc_ptr=cu,
                    num_computed_tokens_ptr=computed,
                    max_num_reqs=capacity,
                    BLOCK_SIZE=COPY_BLOCK,
                ),
                (n + 1,),
                tag,
            )
            twin(
                "input_batch",
                "_combine_sampled_and_draft_tokens_kernel",
                dict(
                    input_ids_ptr=ints((tokens + 3,)),
                    idx_mapping_ptr=mapping,
                    last_sampled_tokens_ptr=ints((capacity,), dtype=torch.int64),
                    query_start_loc_ptr=cu,
                    seq_lens_ptr=seq,
                    prefill_len_ptr=prefill,
                    draft_tokens_ptr=ints((capacity, d)),
                    draft_tokens_stride=d,
                    cu_num_logits_ptr=cu,
                    logits_indices_ptr=full((tokens + 3,), torch.int64),
                    BLOCK_SIZE=triton.next_power_of_2(width),
                    NUM_NEW_SAMPLED_TOKENS=1,
                ),
                (n,),
                tag,
            )
            sampled = (torch.arange(n, dtype=torch.int32) % width) + 1
            rejected = width - sampled
            twin(
                "input_batch",
                "_get_num_sampled_and_rejected_kernel",
                dict(
                    num_sampled_ptr=sampled,
                    num_rejected_ptr=full((n,)),
                    seq_lens_ptr=seq,
                    cu_num_logits_ptr=cu,
                    idx_mapping_ptr=mapping,
                    prefill_len_ptr=prefill,
                ),
                (n,),
                tag,
            )
            twin(
                "input_batch",
                "_post_update_kernel",
                dict(
                    idx_mapping_ptr=mapping,
                    num_computed_tokens_ptr=computed,
                    last_sampled_tokens_ptr=ints((capacity,)),
                    output_bin_counts_ptr=ints((capacity, VOCAB_SIZE), 4),
                    output_bin_counts_stride=VOCAB_SIZE,
                    sampled_tokens_ptr=ints((n, width), 16, torch.int64),
                    sampled_tokens_stride=width,
                    num_sampled_ptr=sampled,
                    num_rejected_ptr=rejected,
                    query_start_loc_ptr=cu,
                    all_token_ids_ptr=all_tokens,
                    all_token_ids_stride=96,
                    total_len_ptr=computed + 1,
                ),
                (n,),
                tag,
                num_warps=1,
            )
            twin(
                "input_batch",
                "_post_update_num_computed_tokens_kernel",
                dict(
                    idx_mapping_ptr=mapping,
                    num_computed_tokens_ptr=computed,
                    query_start_loc_ptr=cu,
                ),
                (n,),
                tag,
            )
            twin(
                "input_batch",
                "_expand_idx_mapping_kernel",
                dict(
                    idx_mapping_ptr=mapping,
                    expanded_idx_mapping_ptr=full((tokens + 3,)),
                    expanded_local_pos_ptr=full((tokens + 3,)),
                    cu_num_logits_ptr=cu,
                    BLOCK_SIZE=triton.next_power_of_2(width),
                ),
                (n,),
                tag,
            )
            twin(
                "gather",
                "_gather_draft_sampled_kernel",
                dict(
                    draft_sampled_ptr=full((tokens + 3,)),
                    pos_ptr=full((tokens + 3,), torch.int64),
                    input_ids_ptr=ints((tokens + 4,)),
                    positions_ptr=torch.arange(tokens + 4, dtype=torch.int64) + 24,
                    logits_indices_ptr=torch.arange(tokens, dtype=torch.int64),
                    expanded_idx_mapping_ptr=expanded,
                    expanded_local_pos_ptr=local,
                    prefill_len_ptr=prefill,
                    num_logits=tokens,
                    BLOCK_SIZE=COPY_BLOCK,
                ),
                (triton.cdiv(tokens, COPY_BLOCK),),
                tag,
            )
            twin(
                "draft_inputs",
                "_prepare_prefill_inputs_kernel",
                dict(
                    last_token_indices_ptr=full((capacity,), torch.int64),
                    draft_current_step_ptr=full((), torch.int32),
                    draft_input_ids_ptr=full((tokens + 4,)),
                    draft_positions_ptr=full((tokens + 4,), torch.int64),
                    draft_query_start_loc_ptr=full((capacity + 1,)),
                    draft_seq_lens_ptr=full((capacity,)),
                    target_input_ids_ptr=ints((tokens + 4,)),
                    target_positions_ptr=torch.arange(tokens + 4, dtype=torch.int64),
                    idx_mapping_ptr=mapping,
                    last_sampled_ptr=ints((capacity,), dtype=torch.int64),
                    next_prefill_tokens_ptr=ints((capacity,)),
                    num_sampled_ptr=sampled - 1,
                    num_rejected_ptr=rejected,
                    query_start_loc_ptr=cu,
                    seq_lens_ptr=seq,
                    max_num_reqs=capacity,
                    BLOCK_SIZE=COPY_BLOCK,
                ),
                (n,),
                tag,
            )
            for advance in (False, True):
                twin(
                    "draft_inputs",
                    "_prepare_decode_inputs_kernel",
                    dict(
                        draft_tokens_ptr=ints((n, d)),
                        draft_tokens_stride=d,
                        target_seq_lens_ptr=seq,
                        num_rejected_ptr=rejected,
                        input_ids_ptr=full((capacity,)),
                        positions_ptr=torch.full((capacity,), 63, dtype=torch.int64),
                        sample_src_positions_ptr=torch.arange(capacity, dtype=torch.int64),
                        query_start_loc_ptr=full((capacity + 1,)),
                        seq_lens_ptr=full((capacity,)),
                        max_model_len=64,
                        max_num_reqs=capacity,
                        BLOCK_SIZE=COPY_BLOCK,
                        ADVANCE_DRAFT_POSITIONS=advance,
                    ),
                    (n + 1,),
                    tag,
                )
                for step in {0, d - 1}:
                    twin(
                        "draft_inputs",
                        "_update_draft_inputs_kernel",
                        dict(
                            output_draft_tokens_ptr=full((capacity, d)),
                            output_draft_tokens_stride=d,
                            next_input_hidden_states_ptr=logits((capacity, 17), torch.float32),
                            next_input_hidden_states_stride=17,
                            input_ids_ptr=ints((capacity,)),
                            positions_ptr=torch.full((capacity,), 63, dtype=torch.int64),
                            sample_src_positions_ptr=torch.arange(capacity, dtype=torch.int64),
                            seq_lens_ptr=torch.full((capacity,), 64, dtype=torch.int32),
                            draft_tokens_ptr=ints((n,)),
                            current_draft_step_ptr=torch.tensor(step, dtype=torch.int32),
                            hidden_states_ptr=logits((n, 17), torch.float32),
                            hidden_states_stride=17,
                            hidden_size=17,
                            max_model_len=64,
                            num_speculative_steps=d,
                            BLOCK_SIZE=COPY_BLOCK,
                            ADVANCE_DRAFT_POSITIONS=advance,
                        ),
                        (n,),
                        tag,
                    )
            for multi in (False, True):
                target = full((capacity, 32))
                outputs = PointerTable([target, target.clone()]) if multi else target
                strides = torch.tensor([32, 32], dtype=torch.int64) if multi else 32
                twin(
                    "buffer_utils",
                    "_apply_write_kernel",
                    dict(
                        output_ptr=outputs,
                        output_stride=strides,
                        write_indices_ptr=mapping,
                        write_starts_ptr=torch.arange(n, dtype=torch.int32),
                        write_contents_ptr=ints((n * width,)),
                        write_cu_lens_ptr=cu[1:],
                        write_group_ids_ptr=(torch.arange(n, dtype=torch.int32) % 2 if multi else None),
                        BLOCK_SIZE=COPY_BLOCK,
                        MULTI_GROUP=multi,
                    ),
                    (n,),
                    tag,
                )
            table = ints((capacity, 16), 128)
            twin(
                "block_table",
                "_gather_block_tables_kernel",
                dict(
                    batch_idx_to_req_idx=mapping,
                    src_block_table_ptrs=PointerTable([table]),
                    dst_block_table_ptrs=PointerTable([full((capacity, 16))]),
                    block_table_strides=torch.tensor([16], dtype=torch.int64),
                    num_blocks_ptr=torch.full((1, capacity), d, dtype=torch.int32),
                    num_blocks_stride=capacity,
                    num_reqs=n,
                    BLOCK_SIZE=COPY_BLOCK,
                ),
                (1, capacity),
                tag,
            )
            slot_mapping = mapping.clone()
            if n > 1:
                slot_mapping[0] = -1
            twin(
                "block_table",
                "_compute_slot_mappings_kernel",
                dict(
                    max_num_tokens=tokens + 4,
                    idx_mapping=slot_mapping,
                    query_start_loc=cu,
                    pos=torch.arange(tokens, dtype=torch.int64) + 30,
                    block_table_ptrs=PointerTable([table]),
                    block_table_strides=torch.tensor([16], dtype=torch.int64),
                    block_sizes=torch.tensor([16], dtype=torch.int32),
                    slot_mapping_enabled=torch.tensor([True]),
                    dcp_sharded=torch.tensor([False]),
                    slot_mappings_ptr=full((1, tokens + 4), torch.int64),
                    slot_mappings_stride=tokens + 4,
                    cp_rank=0,
                    CP_SIZE=1,
                    CP_INTERLEAVE=1,
                    PAD_ID=-1,
                    TRITON_BLOCK_SIZE=COPY_BLOCK,
                ),
                (1, n + 1),
                tag,
            )
        print(f"structure requests={n} complete", flush=True)


@triton.jit
def random_probe(
    hash_ptr,
    uniform_ptr,
    uniform64_ptr,
    philox_ptr,
    seed_ptr,
    pos_ptr,
    count: tl.constexpr,
    BLOCK: tl.constexpr,
):
    seed = tl.load(seed_ptr)
    pos = tl.load(pos_ptr)
    keys = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = keys < count
    tl.store(hash_ptr + keys, murmur3_hash32(seed, pos, keys), mask)
    tl.store(uniform_ptr + keys, murmur3_uniform32(seed, pos, keys), mask)
    tl.store(uniform64_ptr + keys, murmur3_uniform64(seed, pos, keys), mask)
    tl.store(philox_ptr + keys, tl_rand32(seed, pos + keys.to(tl.int64), False), mask)


def random_bits():
    for seed in (0, 1, -1, (1 << 63) - 1, -(1 << 63)):
        for pos in (0, 17, (1 << 32) + 17, DRAFT_NOISE_SALT + 17):
            keys = torch.arange(VOCAB_SIZE, dtype=torch.int64)
            actual = dict(
                hash=torch.empty(VOCAB_SIZE, dtype=torch.int64),
                uniform=torch.empty(VOCAB_SIZE),
                uniform64=torch.empty(VOCAB_SIZE, dtype=torch.float64),
                philox=torch.empty(VOCAB_SIZE),
            )
            try:
                random_probe[(triton.cdiv(VOCAB_SIZE, GUMBEL_BLOCK),)](
                    *actual.values(),
                    torch.tensor(seed, dtype=torch.int64),
                    torch.tensor(pos, dtype=torch.int64),
                    VOCAB_SIZE,
                    GUMBEL_BLOCK,
                )
                expected = dict(
                    hash=rng.murmur3_hash32(seed, pos, keys),
                    uniform=rng.murmur3_uniform32(seed, pos, keys),
                    uniform64=rng.murmur3_uniform64(seed, pos, keys),
                    philox=rng.philox_rand32(seed, pos + keys),
                )
                for name in actual:
                    compare(
                        name,
                        {name: actual[name]},
                        {name: expected[name]},
                        f"seed={seed} pos={pos}",
                    )
            except Exception:
                raise


def sampling(mode=SamplingMode.MIXED):
    for n in REQUEST_COUNTS:
        for d in DRAFT_COUNTS:
            mapping, cu, expanded, local = layout(n, d)
            count, capacity = len(expanded), n + 2
            tag = f"requests={n} drafts={d} mode={mode.value}"
            temps = torch.tensor(([0.0, 0.6, 1.0, 0.9, 1.3, 0.7, 0.0])[:capacity])
            if mode == SamplingMode.GREEDY:
                temps.zero_()
            elif mode == SamplingMode.SAMPLED:
                temps.fill_(0.6)
            position = local.long() + 37
            seeds = torch.arange(capacity, dtype=torch.int64) + (1 << 40)
            for dtype in (torch.float32,):
                values = logits((count, VOCAB_SIZE), dtype)
                values[:, ::13] = NEG_INF
                twin(
                    "gumbel",
                    "_temperature_kernel",
                    dict(
                        logits_ptr=values.float(),
                        logits_stride=VOCAB_SIZE,
                        expanded_idx_mapping_ptr=expanded,
                        temperature_ptr=temps,
                        vocab_size=VOCAB_SIZE,
                        BLOCK_SIZE=VOCAB_BLOCK,
                    ),
                    (count, triton.cdiv(VOCAB_SIZE, VOCAB_BLOCK)),
                    tag + f" dtype={dtype}",
                )
                for cache_enabled in (False, True):
                    if cache_enabled and dtype != torch.float32:
                        continue
                    for use64 in (False, True):
                        sample_rows = n if cache_enabled else count
                        sample_mapping = mapping if cache_enabled else expanded
                        sample_positions = position[:n] if cache_enabled else position
                        sample_values = values[:n] if cache_enabled else values
                        cache = full((capacity, d + 1, VOCAB_SIZE), dtype) if cache_enabled else None
                        cache_column = torch.tensor(d - 1, dtype=torch.int32) if cache_enabled else None
                        blocks_count = triton.cdiv(VOCAB_SIZE, GUMBEL_BLOCK)
                        twin(
                            "gumbel",
                            "_gumbel_sample_kernel",
                            dict(
                                local_argmax_ptr=full((sample_rows, blocks_count), torch.int64),
                                local_argmax_stride=blocks_count,
                                local_max_ptr=full(
                                    (sample_rows, blocks_count),
                                    torch.float64 if use64 else torch.float32,
                                ),
                                local_max_stride=blocks_count,
                                logits_cache_ptr=cache,
                                logits_cache_stride_0=((d + 1) * VOCAB_SIZE if cache_enabled else 0),
                                logits_cache_stride_1=VOCAB_SIZE if cache_enabled else 0,
                                logits_cache_col_ptr=cache_column,
                                logits_cache_source_ptr=(sample_values if cache_enabled else None),
                                logits_cache_source_stride=(VOCAB_SIZE if cache_enabled else 0),
                                logits_ptr=sample_values,
                                logits_stride=VOCAB_SIZE,
                                expanded_idx_mapping_ptr=sample_mapping,
                                seeds_ptr=seeds,
                                pos_ptr=sample_positions,
                                temp_ptr=temps,
                                vocab_size=VOCAB_SIZE,
                                BLOCK_SIZE=GUMBEL_BLOCK,
                                IS_DRAFTING=cache_enabled,
                                APPLY_TEMPERATURE=cache_enabled,
                                USE_FP64=use64,
                                PER_TOKEN_COL=False,
                            ),
                            (sample_rows, blocks_count),
                            tag + f" dtype={dtype} cache={cache_enabled} fp64={use64}",
                        )
            values = logits((count, VOCAB_SIZE))
            twin(
                "penalties",
                "_penalties_kernel",
                dict(
                    logits_ptr=values,
                    logits_stride=VOCAB_SIZE,
                    expanded_idx_mapping_ptr=expanded,
                    token_ids_ptr=ints((count,), 32),
                    expanded_local_pos_ptr=local,
                    repetition_penalty_ptr=torch.full((capacity,), 1.2),
                    frequency_penalty_ptr=torch.full((capacity,), 0.35),
                    presence_penalty_ptr=torch.full((capacity,), -0.2),
                    prompt_bin_mask_ptr=ints((capacity, triton.cdiv(VOCAB_SIZE, BIT_WORD)), 1 << 31),
                    prompt_bin_mask_stride=triton.cdiv(VOCAB_SIZE, BIT_WORD),
                    output_bin_counts_ptr=ints((capacity, VOCAB_SIZE), 5),
                    output_bin_counts_stride=VOCAB_SIZE,
                    vocab_size=VOCAB_SIZE,
                    BLOCK_SIZE=VOCAB_BLOCK,
                ),
                (count, triton.cdiv(VOCAB_SIZE, VOCAB_BLOCK)),
                tag,
            )
            history = ints((capacity, 2 * COPY_BLOCK + 10), 64)
            prompt_lens = torch.full((capacity,), COPY_BLOCK + 7, dtype=torch.int32)
            prefill_lens = prompt_lens + COPY_BLOCK
            twin(
                "penalties",
                "_bincount_kernel",
                dict(
                    expanded_idx_mapping_ptr=mapping,
                    all_token_ids_ptr=history,
                    all_token_ids_stride=history.stride(0),
                    prompt_len_ptr=prompt_lens,
                    prefill_len_ptr=prefill_lens,
                    prompt_bin_mask_ptr=torch.zeros(capacity, triton.cdiv(VOCAB_SIZE, BIT_WORD), dtype=torch.int32),
                    prompt_bin_mask_stride=triton.cdiv(VOCAB_SIZE, BIT_WORD),
                    output_bin_counts_ptr=torch.zeros(capacity, VOCAB_SIZE, dtype=torch.int32),
                    output_bin_counts_stride=VOCAB_SIZE,
                    BLOCK_SIZE=COPY_BLOCK,
                ),
                (n, 3),
                tag,
            )
            mask_stride = d + 2
            mask_indices = torch.cat(
                [torch.arange(mask_stride, dtype=torch.int32) + batch * mask_stride for batch in range(n)]
            )
            twin(
                "structured_outputs",
                "_apply_grammar_bitmask_kernel",
                dict(
                    logits_ptr=values,
                    logits_stride=VOCAB_SIZE,
                    logits_indices_ptr=mask_indices,
                    cu_num_logits_ptr=cu,
                    bitmask_ptr=ints((len(mask_indices), triton.cdiv(VOCAB_SIZE, BIT_WORD)), 1 << 31),
                    bitmask_stride=triton.cdiv(VOCAB_SIZE, BIT_WORD),
                    vocab_size=VOCAB_SIZE,
                    MASK_STRIDE=mask_stride,
                    BLOCK_SIZE=VOCAB_BLOCK,
                ),
                (len(mask_indices), triton.cdiv(VOCAB_SIZE, VOCAB_BLOCK)),
                tag,
            )
            twin(
                "min_p",
                "_min_p_kernel",
                dict(
                    logits_ptr=values,
                    logits_stride=VOCAB_SIZE,
                    expanded_idx_mapping_ptr=expanded,
                    min_p_ptr=torch.full((capacity,), 0.1),
                    vocab_size=VOCAB_SIZE,
                    BLOCK_SIZE=COPY_BLOCK,
                ),
                (count,),
                tag,
            )
            twin(
                "logit_bias",
                "_bias_kernel",
                dict(
                    logits_ptr=values,
                    logits_stride=VOCAB_SIZE,
                    vocab_size=VOCAB_SIZE,
                    expanded_idx_mapping_ptr=expanded,
                    num_allowed_token_ids_ptr=torch.full((capacity,), 4, dtype=torch.int32),
                    allowed_token_ids_ptr=torch.arange(4, dtype=torch.int32).repeat(capacity, 1),
                    allowed_token_ids_stride=4,
                    num_logit_bias_ptr=torch.full((capacity,), 2, dtype=torch.int32),
                    bias_token_ids_ptr=torch.tensor([0, 1], dtype=torch.int32).repeat(capacity, 1),
                    bias_token_ids_stride=2,
                    bias_ptr=torch.tensor([-1.0, 0.5]).repeat(capacity, 1),
                    bias_stride=2,
                    pos_ptr=position,
                    min_lens_ptr=torch.full((capacity,), 100, dtype=torch.int32),
                    num_stop_token_ids_ptr=torch.full((capacity,), 4, dtype=torch.int32),
                    restore_when_all_masked_ptr=torch.ones(capacity, dtype=torch.bool),
                    stop_token_ids_ptr=torch.arange(4, dtype=torch.int32).repeat(capacity, 1),
                    stop_token_ids_stride=4,
                    BLOCK_SIZE=4,
                    LOGITS_BLOCK_SIZE=VOCAB_BLOCK,
                    CHECK_ALL_MASKED_ROWS=True,
                ),
                (count,),
                tag,
            )
            twin(
                "bad_words",
                "_bad_words_kernel",
                dict(
                    logits_ptr=values,
                    logits_stride=VOCAB_SIZE,
                    expanded_idx_mapping_ptr=expanded,
                    bad_word_token_ids_ptr=torch.tensor([0, 1, 2], dtype=torch.int32).repeat(capacity, 1),
                    bad_word_token_ids_stride=3,
                    bad_word_offsets_ptr=torch.tensor([0, 1, 3], dtype=torch.int32).repeat(capacity, 1),
                    bad_word_offsets_stride=3,
                    num_bad_words_ptr=torch.full((capacity,), 2, dtype=torch.int32),
                    all_token_ids_ptr=history,
                    all_token_ids_stride=history.stride(0),
                    prompt_len_ptr=prompt_lens,
                    total_len_ptr=prefill_lens,
                    input_ids_ptr=ints((count,), 3),
                    expanded_local_pos_ptr=local,
                ),
                (count, 2),
                tag,
            )
        print(f"sampling requests={n} complete", flush=True)


def metrics():
    for n in REQUEST_COUNTS:
        for d in DRAFT_COUNTS:
            count = n * (d + 1)
            values = logits((count, VOCAB_SIZE))
            values[:, ::17] = float("nan")
            twin(
                "metrics",
                "_num_nans_kernel",
                dict(
                    logits_ptr=values,
                    logits_stride=values.stride(0),
                    num_nans_ptr=full((count,)),
                    vocab_size=VOCAB_SIZE,
                    BLOCK_SIZE=VOCAB_BLOCK,
                ),
                (count,),
                f"requests={n} drafts={d}",
            )


SOURCES.update(
    {
        "_flatten_sampled_reference@sampling_aux": [
            "v1/worker/gpu/spec_decode/rejection_sampler.py",
            "_flatten_sampled_kernel",
        ],
        "_topk_log_softmax_reference@sampling_aux": ["v1/worker/gpu/sample/logprob.py", "_topk_log_softmax_kernel"],
        "_ranks_reference@sampling_aux": ["v1/worker/gpu/sample/logprob.py", "_ranks_kernel"],
        "_fill_logprob_token_ids_reference@sampling_aux": [
            "v1/worker/gpu/sample/logprob.py",
            "_fill_logprob_token_ids_kernel",
        ],
        "_prompt_logprobs_token_ids_reference@sampling_aux": [
            "v1/worker/gpu/sample/prompt_logprob.py",
            "_prompt_logprobs_token_ids_kernel",
        ],
        "_trace_replay_reference@sampling_aux": ["v1/worker/gpu/sample/trace_replay.py", "_trace_replay_kernel"],
        "_compact_sampling_mask_reference@sampling_aux": [
            "v1/worker/gpu/sample/output.py",
            "_compact_sampling_mask_kernel",
        ],
        "_apply_prompt_embeds_reference@model_inputs": [
            "v1/worker/gpu/model_states/prompt_embeds.py",
            "_apply_prompt_embeds_kernel",
        ],
        "_prepare_rope_positions_reference@model_inputs": [
            "v1/worker/gpu/mm/rope.py",
            "_prepare_rope_positions_kernel",
        ],
    }
)


def auxiliary(n, d):
    mapping, cu, expanded, local = layout(n, d)
    count, capacity, width = n * (d + 1), n + 2, d + 1
    tag = f"requests={n} drafts={d}"
    values = logits((count, VOCAB_SIZE))
    values[:, ::13] = NEG_INF
    ids = ints((count, width), VOCAB_SIZE, torch.int64)
    twin(
        "sampling_aux",
        "_topk_log_softmax_kernel",
        dict(
            output_ptr=full((count, width), torch.float32),
            logits_ptr=values,
            logits_stride=VOCAB_SIZE,
            topk_ids_ptr=ids,
            topk_ids_stride=width,
            topk=width,
            vocab_size=VOCAB_SIZE,
            BLOCK_SIZE=1024,
            TOPK_BLOCK_SIZE=triton.next_power_of_2(width),
        ),
        (count,),
        tag,
    )
    twin(
        "sampling_aux",
        "_ranks_kernel",
        dict(
            output_ptr=full((count,), torch.int64),
            logits_ptr=values,
            logits_stride=VOCAB_SIZE,
            token_ids_ptr=ids[:, 0].contiguous(),
            vocab_size=VOCAB_SIZE,
            BLOCK_SIZE=8192,
        ),
        (count,),
        tag,
    )
    twin(
        "sampling_aux",
        "_fill_logprob_token_ids_kernel",
        dict(
            out_token_ids_ptr=full((count, width + 1), torch.int64),
            out_token_ids_stride=width + 1,
            out_valid_mask_ptr=torch.zeros(count, width + 1, dtype=torch.bool),
            out_valid_mask_stride=width + 1,
            sampled_token_ids_ptr=ids[:, 0].contiguous(),
            topk_indices_ptr=ids.int(),
            topk_indices_stride=width,
            expanded_idx_mapping_ptr=expanded,
            num_per_req_token_ids_ptr=torch.arange(capacity, dtype=torch.int32) % width,
            per_req_token_ids_ptr=ints((capacity, width)),
            per_req_token_ids_stride=width,
            NUM_TOPK=width,
            PADDED_COLS=triton.next_power_of_2(width),
        ),
        (count,),
        tag,
    )
    twin(
        "sampling_aux",
        "_flatten_sampled_kernel",
        dict(
            flat_sampled_ptr=full((count,)),
            sampled_ptr=ints((n, width)),
            sampled_stride=width,
            num_sampled_ptr=torch.arange(n, dtype=torch.int32) % width + 1,
            cu_num_logits_ptr=cu,
        ),
        (n,),
        tag,
        num_warps=1,
    )
    twin(
        "sampling_aux",
        "_prompt_logprobs_token_ids_kernel",
        dict(
            prompt_logprobs_token_ids_ptr=full((count,), torch.int64),
            query_start_loc_ptr=cu,
            idx_mapping_ptr=mapping,
            num_computed_tokens_ptr=torch.arange(capacity, dtype=torch.int32),
            all_token_ids_ptr=ints((capacity, 32)),
            all_token_ids_stride=32,
            BLOCK_SIZE=1024,
        ),
        (n,),
        tag,
    )
    twin(
        "sampling_aux",
        "_trace_replay_kernel",
        dict(
            sampled_ptr=full((n,), torch.int64),
            idx_mapping_ptr=mapping,
            trace_token_ids_ptr=ints((capacity, width)),
            trace_token_ids_stride=width,
            trace_len_ptr=torch.full((capacity,), d, dtype=torch.int32),
            total_len_ptr=torch.arange(capacity, dtype=torch.int32),
            prompt_len_ptr=torch.ones(capacity, dtype=torch.int32),
        ),
        (n,),
        tag,
    )
    twin(
        "sampling_aux",
        "_compact_sampling_mask_kernel",
        dict(
            logits_ptr=values,
            logits_row_stride=VOCAB_SIZE,
            logits_col_stride=1,
            cu_num_logits_ptr=cu,
            num_sampled_tokens_ptr=torch.arange(n, dtype=torch.int32) % width + 1,
            token_ids_ptr=full((count, 32)),
            token_ids_row_stride=32,
            packed_mask_ptr=torch.full((count, (VOCAB_SIZE + 7) // 8), 177, dtype=torch.uint8),
            packed_mask_row_stride=(VOCAB_SIZE + 7) // 8,
            counts_ptr=full((count,)),
            vocab_size=VOCAB_SIZE,
            max_num_kept=32,
            ROWS_PER_REQUEST=width,
            BLOCK_SIZE=8192,
        ),
        (count,),
        tag,
    )
    for dtype in (torch.float32,):
        twin(
            "model_inputs",
            "_apply_prompt_embeds_kernel",
            dict(
                inputs_embeds_ptr=logits((count, 17), dtype),
                inputs_embeds_stride=17,
                embeds_ptrs_ptr=PointerTable([logits((16, 17), dtype) for _ in range(capacity)]),
                mask_ptrs_ptr=PointerTable([ints((16,), 2, torch.uint8) for _ in range(capacity)]),
                embeds_lens_ptr=torch.full((capacity,), 16, dtype=torch.int32),
                idx_mapping_ptr=mapping,
                query_start_loc_ptr=cu,
                num_computed_tokens_ptr=torch.arange(capacity, dtype=torch.int32),
                hidden_size=17,
                TOKEN_BLOCK=16,
                BLOCK_SIZE=1024,
            ),
            (n, triton.cdiv(width, 16)),
            tag,
        )
    twin(
        "model_inputs",
        "_prepare_rope_positions_kernel",
        dict(
            positions_ptr=full((3, count), torch.int64),
            positions_stride=count,
            prefill_positions_ptr=ints((capacity, 3, 32), 1024, torch.int64),
            prefill_positions_stride0=96,
            prefill_positions_stride1=32,
            prefill_delta_ptr=torch.arange(capacity, dtype=torch.int64),
            idx_mapping_ptr=mapping,
            query_start_loc_ptr=cu,
            prefill_lens_ptr=torch.full((capacity,), 3, dtype=torch.int32),
            num_computed_tokens_ptr=torch.arange(capacity, dtype=torch.int32),
            BLOCK_SIZE=1024,
            NUM_DIMS=3,
        ),
        (n,),
        tag,
    )


SOURCES.update(
    {
        "_update_committed_marker_cache_reference@thinking_budget": [
            "v1/worker/gpu/sample/thinking_budget.py",
            "_update_committed_marker_cache_kernel",
        ],
        "_thinking_budget_reference@thinking_budget": [
            "v1/worker/gpu/sample/thinking_budget.py",
            "_thinking_budget_kernel",
        ],
    }
)


def thinking(n, d):
    mapping, cu, expanded, local = layout(n, d)
    capacity, count = n + 2, n * (d + 1)
    tag = f"requests={n} drafts={d}"
    tokens = ints((capacity, 32), 16)
    tokens[:, 2:4] = torch.tensor([3, 4])
    tokens[::2, 8:10] = torch.tensor([5, 6])
    arguments = dict(
        req_ids_ptr=mapping,
        thinking_token_budget_ptr=torch.arange(capacity, dtype=torch.int32) - 1,
        all_token_ids_ptr=tokens,
        all_token_ids_stride=32,
        total_len_ptr=torch.full((capacity,), 12, dtype=torch.int32),
        cached_last_start_ptr=torch.full((capacity,), -1, dtype=torch.int32),
        cached_last_end_ptr=torch.full((capacity,), -1, dtype=torch.int32),
        cached_scan_pos_ptr=torch.zeros(capacity, dtype=torch.int32),
        reasoning_start_token_ids_ptr=torch.tensor([3, 4], dtype=torch.int32),
        natural_reasoning_end_token_ids_ptr=torch.tensor([5, 6], dtype=torch.int32),
        START_LEN=2,
        NATURAL_END_LEN=2,
        MAX_LEN=2,
        BLOCK=1024,
    )
    native, _ = twin("thinking_budget", "_update_committed_marker_cache_kernel", arguments, (n,), tag)
    native["total_len_ptr"].add_(2)
    native, _ = twin("thinking_budget", "_update_committed_marker_cache_kernel", native, (n,), tag)
    for key in ("req_ids_ptr", "cached_scan_pos_ptr", "MAX_LEN", "BLOCK"):
        native.pop(key)
    native.update(
        logits_ptr=logits((count, VOCAB_SIZE)),
        logits_stride=VOCAB_SIZE,
        expanded_idx_mapping_ptr=expanded,
        input_ids_ptr=ints((count,), 16),
        expanded_local_pos_ptr=local,
        reasoning_end_token_ids_ptr=torch.tensor([7, 8, 9], dtype=torch.int32),
        END_LEN=3,
    )
    twin("thinking_budget", "_thinking_budget_kernel", native, (count,), tag)


class KernelComparison:
    def __init__(self, name, original, case):
        self.name, self.original, self.case = name, original, case

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            num_warps = kwargs.pop("num_warps", 4)
            bound = inspect.signature(self.original.fn).bind(*args, **kwargs)
            bound.apply_defaults()
            arguments = dict(bound.arguments)
            actual, expected = twin("rejection", self.name, arguments, grid, self.case, num_warps, self.original)
            for name, value in arguments.items():
                if isinstance(value, torch.Tensor):
                    value.copy_(expected[name])

        return launch


def rejection(n, d, mode, has_draft, block):
    from types import FunctionType
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as engine

    mapping, cu, expanded, local = layout(n, d)
    capacity, count = n + 2, len(expanded)
    tag = f"requests={n} drafts={d} mode={mode.value} draft_logits={has_draft} block={block}"
    temperature = torch.zeros(capacity) if mode == SamplingMode.GREEDY else torch.full((capacity,), 0.6)
    if mode == SamplingMode.MIXED:
        temperature[::2] = 0
    target = logits((count, VOCAB_SIZE))
    target[:, ::5] = NEG_INF
    draft = logits((capacity, d, VOCAB_SIZE)) if has_draft else None
    if draft is not None:
        draft[:, :, 128:] = NEG_INF
    drafted = ints((count + int(block),), 128)
    if block:
        # Guard unused roots and the final allocation slot against the CPU backend scalar-mask defect.
        # The separate boundary regression requires the source semantics without these guards.
        drafted[cu.long()] = -1
    for batch in range(n):
        start = int(cu[batch])
        for step in range(d):
            if step < batch % (d + 1):
                drafted[start + step + 1] = target[start + step].argmax()
    if n > 1:
        drafted[1] = -1
    namespace = vars(engine).copy()
    for name, original in vars(engine).items():
        if name.removesuffix("_kernel") + "_reference@rejection" in SOURCES:
            namespace[name] = KernelComparison(name, original, tag)
    # Reuse the engine's code object and default arguments, including its real tile sizes.
    launch = FunctionType(engine.rejection_sample.__code__, namespace, argdefs=engine.rejection_sample.__defaults__)
    launch.__kwdefaults__ = engine.rejection_sample.__kwdefaults__
    sampled, num_sampled = launch(
        target,
        draft,
        drafted,
        cu,
        local.long() + 37,
        mapping,
        expanded,
        local,
        temperature,
        torch.arange(capacity, dtype=torch.int64) + (1 << 40),
        d,
        use_block_verification=block,
    )
    assert bool(((num_sampled >= 1) & (num_sampled <= d + 1)).all())
    assert bool(
        (
            (sampled[torch.arange(n), num_sampled.long() - 1] >= 0)
            & (sampled[torch.arange(n), num_sampled.long() - 1] < VOCAB_SIZE)
        ).all()
    )


SOURCES.update(
    {
        "_build_shard_plan_reference@batch_shard": ["v1/worker/gpu/sample/batch_shard.py", "_build_shard_plan_kernel"],
        "_pack_sampler_output_reference@batch_shard": [
            "v1/worker/gpu/sample/batch_shard.py",
            "_pack_sampler_output_kernel",
        ],
        "_unpack_gathered_output_reference@batch_shard": [
            "v1/worker/gpu/sample/batch_shard.py",
            "_unpack_gathered_output_kernel",
        ],
        "_pack_logprobs_reference@batch_shard": ["v1/worker/gpu/sample/batch_shard.py", "_pack_logprobs_kernel"],
        "_unpack_logprobs_reference@batch_shard": ["v1/worker/gpu/sample/batch_shard.py", "_unpack_logprobs_kernel"],
    }
)


def shards(n, d):
    mapping, cu, expanded, local = layout(n, d)
    capacity, count, width = n + 2, n * (d + 1), d + 1
    tag = f"requests={n} drafts={d}"
    for rank in (0, 1):
        twin(
            "batch_shard",
            "_build_shard_plan_kernel",
            dict(
                idx_mapping_ptr=mapping,
                cu_num_logits_ptr=cu,
                query_start_loc_ptr=cu,
                seq_lens_ptr=ints((n,), 32),
                sorted_logits_indices_ptr=full((count,), torch.int64),
                gathered_src_indices_ptr=full((n,), torch.int64),
                local_idx_mapping_ptr=full((n,)),
                local_cu_num_logits_ptr=full((n + 1,)),
                local_logits_indices_ptr=full((count,), torch.int64),
                local_expanded_idx_mapping_ptr=full((count,)),
                local_expanded_local_pos_ptr=full((count,)),
                local_seq_lens_ptr=full((n,)),
                num_reqs=n,
                local_logits_start=int((mapping % 2 < rank).sum()) * width,
                max_num_reqs_per_rank=n,
                TP_SIZE=2,
                TP_RANK=rank,
                PADDED_NUM_REQS=triton.next_power_of_2(n),
                PADDED_NUM_LOGITS_PER_REQ=triton.next_power_of_2(width),
            ),
            (n,),
            tag,
            num_warps=1,
        )
    twin(
        "batch_shard",
        "_pack_sampler_output_kernel",
        dict(
            packed_ptr=full((capacity, width + 3), torch.int64),
            packed_stride=width + 3,
            sampled_token_ids_ptr=ints((n, d), dtype=torch.int64),
            sampled_token_ids_stride=d,
            num_sampled_ptr=ints((n,), d + 1),
            num_rejected_ptr=ints((n,), d + 1),
            num_nans_ptr=ints((count,), 5),
            local_cu_num_logits_ptr=cu,
            max_num_logits_per_req=width,
            num_src_cols=d,
            BLOCK_SIZE=triton.next_power_of_2(width),
        ),
        (n,),
        tag,
    )
    twin(
        "batch_shard",
        "_unpack_gathered_output_kernel",
        dict(
            gathered_ptr=ints((capacity, width + 3), dtype=torch.int64),
            gathered_stride=width + 3,
            gathered_src_indices_ptr=mapping,
            sampled_token_ids_ptr=full((n, width), torch.int64),
            num_sampled_ptr=full((n,)),
            num_rejected_ptr=full((n,)),
            num_nans_ptr=full((n,)),
            max_num_logits_per_req=width,
            BLOCK_SIZE=triton.next_power_of_2(width),
        ),
        (n,),
        tag,
    )
    twin(
        "batch_shard",
        "_pack_logprobs_kernel",
        dict(
            send_ids_ptr=full((capacity * width, width + 1), torch.int64),
            send_ids_stride=width + 1,
            send_logprobs_ptr=full((capacity * width, width), torch.float32),
            send_logprobs_stride=width,
            src_ids_ptr=ints((count, d), dtype=torch.int64),
            src_ids_stride=d,
            src_logprobs_ptr=logits((count, d)),
            src_logprobs_stride=d,
            selected_token_ranks_ptr=ints((count,)),
            local_cu_num_logits_ptr=cu,
            max_num_logits_per_req=width,
            num_logprob_cols=width,
            num_src_cols=d,
            BLOCK_SIZE=triton.next_power_of_2(width),
        ),
        (n, width),
        tag,
    )
    twin(
        "batch_shard",
        "_unpack_logprobs_kernel",
        dict(
            gathered_ids_ptr=ints((capacity * width, width + 1), dtype=torch.int64),
            gathered_ids_stride=width + 1,
            gathered_logprobs_ptr=logits((capacity * width, width)),
            gathered_logprobs_stride=width,
            gathered_src_indices_ptr=mapping,
            cu_num_logits_ptr=cu,
            logprob_token_ids_ptr=full((count, width), torch.int64),
            logprobs_ptr=full((count, width), torch.float32),
            selected_token_ranks_ptr=full((count,), torch.int64),
            max_num_logits_per_req=width,
            num_logprob_cols=width,
            BLOCK_SIZE=triton.next_power_of_2(width),
        ),
        (n, width),
        tag,
    )


SOURCES.update(
    {
        "_repeated_context_mask_reference@watermark": [
            "v1/worker/gpu/sample/watermark.py",
            "_repeated_context_mask_kernel",
        ]
    }
)

SOURCES.update(
    {
        "_accumulate_reference@acceptance": ["v1/worker/gpu/spec_decode/acceptance_estimator.py", "_accumulate_kernel"],
        "_refit_reference@acceptance": ["v1/worker/gpu/spec_decode/acceptance_estimator.py", "_refit_kernel"],
        "_local_max_sumexp_reference@acceptance": [
            "v1/worker/gpu/spec_decode/acceptance_estimator.py",
            "_local_max_sumexp_kernel",
        ],
        "_predict_reference@acceptance": ["v1/worker/gpu/spec_decode/acceptance_estimator.py", "_predict_kernel"],
    }
)

SOURCES.update(
    {
        "_scatter_num_accepted_reference@model_states": [
            "v1/worker/gpu/model_states/mamba_hybrid.py",
            "_scatter_num_accepted_kernel",
        ],
        "_fill_num_accepted_reference@model_states": [
            "v1/worker/gpu/model_states/mamba_hybrid.py",
            "_fill_num_accepted_kernel",
        ],
    }
)


def acceptance(n, d):
    mapping, cu, expanded, local = layout(n, d)
    capacity, count = n + 2, n * d
    tag = f"requests={n} drafts={d}"
    twin(
        "acceptance",
        "_accumulate_kernel",
        dict(
            info_ptr=torch.zeros(d, 3),
            grad_ptr=torch.zeros(d, 2),
            idx_mapping_ptr=mapping,
            num_sampled_ptr=torch.arange(n, dtype=torch.int32) % (d + 1) + 1,
            num_rejected_ptr=torch.full((n,), d, dtype=torch.int32),
            features_ptr=logits((capacity, d)),
            features_stride=d,
            pred_ptr=torch.sigmoid(logits((capacity, d))),
            pred_stride=d,
            counts_ptr=torch.zeros(d),
            num_reqs=n,
            BLOCK_R=256,
        ),
        (d,),
        tag,
        num_warps=1,
    )
    twin(
        "acceptance",
        "_refit_kernel",
        dict(
            slope_ptr=torch.tensor([0.5]),
            intercepts_ptr=torch.zeros(d),
            info_ptr=torch.ones(d, 3),
            info_row_stride=3,
            grad_ptr=logits((d, 2)),
            grad_row_stride=2,
            counts_ptr=torch.full((d,), 3.0),
            NUM_SPECULATIVE_STEPS=d,
            L2=1e-3,
            DAMPING=50.0,
            BLOCK=triton.next_power_of_2(d),
        ),
        (1,),
        tag,
    )
    block = 4096
    num_blocks = triton.cdiv(VOCAB_SIZE, block)
    args = dict(
        local_max_ptr=full((count, num_blocks), torch.float32),
        local_max_stride=num_blocks,
        local_sumexp_ptr=full((count, num_blocks), torch.float32),
        local_sumexp_stride=num_blocks,
        logits_ptr=logits((count, VOCAB_SIZE)),
        logits_stride=VOCAB_SIZE,
        idx_mapping_ptr=mapping.repeat_interleave(d),
        idx_mapping_stride=1,
        temperature_ptr=torch.arange(capacity, dtype=torch.float32) / 2,
        num_tokens=count,
        vocab_size=VOCAB_SIZE,
        BLOCK_SIZE=block,
    )
    native, _ = twin("acceptance", "_local_max_sumexp_kernel", args, (count, num_blocks), tag)
    for key in ("logits_ptr", "logits_stride", "temperature_ptr", "vocab_size", "BLOCK_SIZE"):
        native.pop(key)
    native.update(
        features_ptr=full((capacity, d), torch.float32),
        features_stride=d,
        pred_ptr=full((capacity, d), torch.float32),
        pred_stride=d,
        conf_ptr=full((n, d), torch.float32),
        conf_stride=d,
        slope_ptr=torch.tensor([0.5]),
        intercepts_ptr=torch.zeros(d),
        step_ptr=torch.arange(d, dtype=torch.int32).repeat(n),
        vocab_num_blocks=num_blocks,
        per_token_step=True,
        NUM_SPECULATIVE_STEPS=d,
        MAX_LOG_ODDS=40.0,
        PADDED_VOCAB_NUM_BLOCKS=triton.next_power_of_2(num_blocks),
    )
    twin("acceptance", "_predict_kernel", native, (count,), tag)
    for name in ("_scatter_num_accepted_kernel", "_fill_num_accepted_kernel"):
        args = dict(idx_mapping_ptr=mapping, num_accepted_ptr=full((capacity,)))
        if name == "_scatter_num_accepted_kernel":
            args["num_sampled_ptr"] = torch.arange(n, dtype=torch.int32)
        else:
            args["num_sampled"] = d
        twin("model_states", name, args, (n,), tag)


def watermark(n, d):
    mapping, cu, expanded, local = layout(n, d)
    capacity, count = n + 2, n * (d + 1)
    tag = f"requests={n} drafts={d}"
    for include_prompt in (False, True):
        twin(
            "watermark",
            "_repeated_context_mask_kernel",
            dict(
                output_ptr=torch.zeros(count, dtype=torch.bool),
                all_token_ids_ptr=ints((capacity, 32), 4),
                all_token_ids_stride=32,
                req_indices_ptr=expanded,
                prompt_lens_ptr=torch.full((capacity,), 4, dtype=torch.int32),
                total_lens_ptr=torch.full((capacity,), 12, dtype=torch.int32),
                history_offsets_ptr=local,
                history_offsets_stride=1,
                contexts_ptr=ints((count, 2), 4),
                context_stride=2,
                local_positions_ptr=local,
                prior_contexts_ptr=None,
                prior_contexts_stride_0=0,
                prior_contexts_stride_1=0,
                steps_ptr=None,
                steps_stride=0,
                enabled_ptr=None,
                CONTEXT_WIDTH=2,
                NUM_SPECULATIVE_STEPS=d,
                MAX_HISTORY=8,
                INCLUDE_PROMPT=include_prompt,
                SKIP_PARTIAL_CONTEXT=True,
                HAS_HISTORY_OFFSETS=True,
                SPECULATIVE_CONTEXTS=True,
                DRAFT_CONTEXTS=False,
                BLOCK=1024,
            ),
            (count,),
            tag,
        )


SOURCES.update(
    {
        "preprocess_mamba_align_fused_reference@mamba": [
            "v1/worker/mamba_utils.py",
            "preprocess_mamba_align_fused_kernel",
        ],
        "precopy_mamba_align_fused_reference@mamba": ["v1/worker/mamba_utils.py", "precopy_mamba_align_fused_kernel"],
        "postprocess_mamba_fused_reference@mamba": ["v1/worker/mamba_utils.py", "postprocess_mamba_fused_kernel"],
    }
)


def mamba(n, d):
    mapping, cu, expanded, local = layout(n, d)
    capacity = n + 2
    tag = f"requests={n} drafts={d}"
    twin(
        "mamba",
        "preprocess_mamba_align_fused_kernel",
        dict(
            idx_mapping_ptr=mapping,
            state_idx_ptr=torch.zeros(capacity, dtype=torch.int32),
            num_computed_tokens_ptr=torch.arange(capacity, dtype=torch.int32) + 3,
            query_start_loc_ptr=cu,
            num_accepted_tokens_ptr=torch.full((capacity,), d + 1, dtype=torch.int32),
            src_col_ptr=full((capacity,)),
            src_off_ptr=full((capacity,)),
            num_reqs=n,
            BLOCK_SIZE=256,
            MAMBA_BLOCK_SIZE=4,
        ),
        (triton.cdiv(n, 256),),
        tag,
    )
    width = d + 2
    stride = d + 4
    table = torch.arange(capacity * stride, dtype=torch.int32).view(capacity, stride)
    for dim_first in (False, True):
        conv_shape = (capacity * stride, 3, width) if dim_first else (capacity * stride, width, 3)
        common = dict(
            block_table_ptrs_ptr=PointerTable([table]),
            block_table_stride_req=stride,
            state_base_addrs_ptr=PointerTable([logits(conv_shape), logits((capacity * stride, 3, 2))]),
            state_block_strides_ptr=torch.tensor([width * 3 * 4, 6 * 4], dtype=torch.int64),
            state_elem_sizes_ptr=torch.tensor([4, 4], dtype=torch.int32),
            state_inner_sizes_ptr=torch.tensor([3, 6], dtype=torch.int64),
            state_conv_widths_ptr=torch.tensor([width, 0], dtype=torch.int32),
            state_group_indices_ptr=torch.tensor([0, 0], dtype=torch.int32),
            state_dim_row_count_ptr=torch.tensor([3, 0], dtype=torch.int32),
            state_dim_row_stride_ptr=torch.tensor([width * 4, 0], dtype=torch.int64),
            idx_mapping_ptr=mapping,
            num_reqs=n,
            COPY_BLOCK_SIZE=1024,
            CONV_STATE_DIM_FIRST=dim_first,
            HAS_IDX_MAPPING=True,
            TEMPORAL_TILES=1,
        )
        args = dict(
            common,
            mamba_state_idx_ptr=torch.full((capacity,), 2, dtype=torch.int32),
            src_col_ptr=torch.zeros(capacity, dtype=torch.int32),
            token_bias_ptr=torch.full((capacity,), d, dtype=torch.int32),
        )
        twin("mamba", "precopy_mamba_align_fused_kernel", args, (n, 2, 1), tag)
        args = dict(
            common,
            num_accepted_tokens_ptr=torch.full((capacity,), d + 1, dtype=torch.int32),
            mamba_state_idx_ptr=torch.zeros(capacity, dtype=torch.int32),
            num_scheduled_tokens_ptr=None,
            num_computed_tokens_ptr=torch.full((capacity,), 12, dtype=torch.int32),
            num_draft_tokens_ptr=None,
            num_accepted_tokens_out_ptr=full((capacity,)),
            block_size=4,
            PRECOMPUTED_NEW_COMPUTED=True,
        )
        twin("mamba", "postprocess_mamba_fused_kernel", args, (n, 2, 1), tag)


SOURCES["_dcp_local_seq_lens_reference@model_inputs"] = ["v1/worker/gpu/cp_utils.py", "_dcp_local_seq_lens_kernel"]


def context_parallel(n, d):
    twin(
        "model_inputs",
        "_dcp_local_seq_lens_kernel",
        dict(
            out_ptr=full((n + 2,)),
            seq_lens_ptr=ints((n + 2,), 96),
            dcp_size=2,
            dcp_rank=1,
            cp_interleave=d,
            num_reqs=n,
            max_num_reqs=n + 2,
            BLOCK_SIZE=128,
        ),
        (triton.cdiv(n + 2, 128),),
        f"requests={n} drafts={d}",
    )
