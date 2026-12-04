# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""vLLM's Model Runner V2 on a host whose Triton has no backend for it, a CPU without Triton's CPU backend.

The runner prepares its batches and samples with Triton kernels. vLLM's kernel registry
(``vllm/triton_utils/dispatcher.py``) lets a platform put its own implementation behind a kernel's name, and
:func:`register` puts a torch function behind every kernel the runner launches. Each function takes the arguments of
the kernel it stands in for and writes the same outputs.
"""


def register() -> None:
    """Register the torch kernels where vLLM reports no usable Triton. Elsewhere it does nothing."""
    from vllm.triton_utils import HAS_TRITON, triton

    if HAS_TRITON:
        return
    try:
        from triton import next_power_of_2
    except ImportError:  # no triton package at all: vLLM keeps Model Runner V1, as it does without the harness
        return
    from vllm.triton_utils.dispatcher import register_kernels

    from eagle_harness.vllm.runner_kernels import (
        acceptance,
        bad_words,
        batch_shard,
        block_table,
        buffer_utils,
        draft_inputs,
        gather,
        gumbel,
        input_batch,
        logit_bias,
        mamba,
        metrics,
        min_p,
        model_inputs,
        model_states,
        penalties,
        rejection,
        sampling_aux,
        structured_outputs,
        thinking_budget,
        watermark,
    )
    from eagle_harness.vllm.runner_kernels.constants import RunnerKernel

    # vLLM's stand-in for the triton module lacks this host function, which the runner calls outside a kernel.
    triton.next_power_of_2 = next_power_of_2
    kernels = {
        RunnerKernel.ACCUMULATE: acceptance._accumulate_kernel,
        RunnerKernel.LOCAL_MAX_SUMEXP: acceptance._local_max_sumexp_kernel,
        RunnerKernel.PREDICT: acceptance._predict_kernel,
        RunnerKernel.REFIT: acceptance._refit_kernel,
        RunnerKernel.BAD_WORDS: bad_words._bad_words_kernel,
        RunnerKernel.BUILD_SHARD_PLAN: batch_shard._build_shard_plan_kernel,
        RunnerKernel.PACK_LOGPROBS: batch_shard._pack_logprobs_kernel,
        RunnerKernel.PACK_SAMPLER_OUTPUT: batch_shard._pack_sampler_output_kernel,
        RunnerKernel.UNPACK_GATHERED_OUTPUT: batch_shard._unpack_gathered_output_kernel,
        RunnerKernel.UNPACK_LOGPROBS: batch_shard._unpack_logprobs_kernel,
        RunnerKernel.COMPUTE_SLOT_MAPPINGS: block_table._compute_slot_mappings_kernel,
        RunnerKernel.GATHER_BLOCK_TABLES: block_table._gather_block_tables_kernel,
        RunnerKernel.APPLY_WRITE: buffer_utils._apply_write_kernel,
        RunnerKernel.PREPARE_DECODE_INPUTS: draft_inputs._prepare_decode_inputs_kernel,
        RunnerKernel.DRAFT_PREPARE_PREFILL_INPUTS: draft_inputs._prepare_prefill_inputs_kernel,
        RunnerKernel.UPDATE_DRAFT_INPUTS: draft_inputs._update_draft_inputs_kernel,
        RunnerKernel.GATHER_DRAFT_SAMPLED: gather._gather_draft_sampled_kernel,
        RunnerKernel.GUMBEL_SAMPLE: gumbel._gumbel_sample_kernel,
        RunnerKernel.TEMPERATURE: gumbel._temperature_kernel,
        RunnerKernel.COMBINE_SAMPLED_AND_DRAFT_TOKENS: input_batch._combine_sampled_and_draft_tokens_kernel,
        RunnerKernel.EXPAND_IDX_MAPPING: input_batch._expand_idx_mapping_kernel,
        RunnerKernel.GET_NUM_SAMPLED_AND_REJECTED: input_batch._get_num_sampled_and_rejected_kernel,
        RunnerKernel.POST_UPDATE: input_batch._post_update_kernel,
        RunnerKernel.POST_UPDATE_NUM_COMPUTED_TOKENS: input_batch._post_update_num_computed_tokens_kernel,
        RunnerKernel.PREPARE_POS_SEQ_LENS: input_batch._prepare_pos_seq_lens_kernel,
        RunnerKernel.PREPARE_PREFILL_INPUTS: input_batch._prepare_prefill_inputs_kernel,
        RunnerKernel.BIAS: logit_bias._bias_kernel,
        RunnerKernel.POSTPROCESS_MAMBA_FUSED: mamba.postprocess_mamba_fused_kernel,
        RunnerKernel.PRECOPY_MAMBA_ALIGN_FUSED: mamba.precopy_mamba_align_fused_kernel,
        RunnerKernel.PREPROCESS_MAMBA_ALIGN_FUSED: mamba.preprocess_mamba_align_fused_kernel,
        RunnerKernel.NUM_NANS: metrics._num_nans_kernel,
        RunnerKernel.MIN_P: min_p._min_p_kernel,
        RunnerKernel.APPLY_PROMPT_EMBEDS: model_inputs._apply_prompt_embeds_kernel,
        RunnerKernel.DCP_LOCAL_SEQ_LENS: model_inputs._dcp_local_seq_lens_kernel,
        RunnerKernel.PREPARE_ROPE_POSITIONS: model_inputs._prepare_rope_positions_kernel,
        RunnerKernel.FILL_NUM_ACCEPTED: model_states._fill_num_accepted_kernel,
        RunnerKernel.SCATTER_NUM_ACCEPTED: model_states._scatter_num_accepted_kernel,
        RunnerKernel.BINCOUNT: penalties._bincount_kernel,
        RunnerKernel.PENALTIES: penalties._penalties_kernel,
        RunnerKernel.COMPUTE_CUMULATIVE_LOG_P: rejection._compute_cumulative_log_p_kernel,
        RunnerKernel.COMPUTE_LOCAL_LOGITS_STATS: rejection._compute_local_logits_stats_kernel,
        RunnerKernel.COMPUTE_LOCAL_RESIDUAL_MASS: rejection._compute_local_residual_mass_kernel,
        RunnerKernel.INSERT_RESAMPLED: rejection._insert_resampled_kernel,
        RunnerKernel.REJECTION: rejection._rejection_kernel,
        RunnerKernel.RESAMPLE: rejection._resample_kernel,
        RunnerKernel.COMPACT_SAMPLING_MASK: sampling_aux._compact_sampling_mask_kernel,
        RunnerKernel.FILL_LOGPROB_TOKEN_IDS: sampling_aux._fill_logprob_token_ids_kernel,
        RunnerKernel.FLATTEN_SAMPLED: sampling_aux._flatten_sampled_kernel,
        RunnerKernel.PROMPT_LOGPROBS_TOKEN_IDS: sampling_aux._prompt_logprobs_token_ids_kernel,
        RunnerKernel.RANKS: sampling_aux._ranks_kernel,
        RunnerKernel.TOPK_LOG_SOFTMAX: sampling_aux._topk_log_softmax_kernel,
        RunnerKernel.TRACE_REPLAY: sampling_aux._trace_replay_kernel,
        RunnerKernel.APPLY_GRAMMAR_BITMASK: structured_outputs._apply_grammar_bitmask_kernel,
        RunnerKernel.THINKING_BUDGET: thinking_budget._thinking_budget_kernel,
        RunnerKernel.UPDATE_COMMITTED_MARKER_CACHE: thinking_budget._update_committed_marker_cache_kernel,
        RunnerKernel.REPEATED_CONTEXT_MASK: watermark._repeated_context_mask_kernel,
    }
    register_kernels({kernel.value: implementation for kernel, implementation in kernels.items()})

    # vLLM's config sends a server without Triton to Model Runner V1 and refuses V2 outright ("Model Runner V2
    # requires Triton", vllm/config/vllm.py). The kernels above stand in for Triton on this host, so the harness tells
    # the config that V2 has its kernels. Plain decoding then runs on V2 as well, on the same kernels.
    import vllm.config.vllm as engine_config

    engine_config.HAS_TRITON = True
