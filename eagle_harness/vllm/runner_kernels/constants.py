# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""The engine kernels that the torch kernels stand in for, and the constants of their arithmetic."""

import enum


class RunnerKernel(str, enum.Enum):
    """A Triton kernel of vLLM's Model Runner V2, by the name the engine's kernel registry takes."""

    DCP_LOCAL_SEQ_LENS = "vllm.v1.worker.gpu.cp_utils._dcp_local_seq_lens_kernel"
    COMPUTE_SLOT_MAPPINGS = "vllm.v1.worker.gpu.block_table._compute_slot_mappings_kernel"
    GATHER_BLOCK_TABLES = "vllm.v1.worker.gpu.block_table._gather_block_tables_kernel"
    APPLY_WRITE = "vllm.v1.worker.gpu.buffer_utils._apply_write_kernel"
    COMBINE_SAMPLED_AND_DRAFT_TOKENS = "vllm.v1.worker.gpu.input_batch._combine_sampled_and_draft_tokens_kernel"
    EXPAND_IDX_MAPPING = "vllm.v1.worker.gpu.input_batch._expand_idx_mapping_kernel"
    GET_NUM_SAMPLED_AND_REJECTED = "vllm.v1.worker.gpu.input_batch._get_num_sampled_and_rejected_kernel"
    POST_UPDATE = "vllm.v1.worker.gpu.input_batch._post_update_kernel"
    POST_UPDATE_NUM_COMPUTED_TOKENS = "vllm.v1.worker.gpu.input_batch._post_update_num_computed_tokens_kernel"
    PREPARE_POS_SEQ_LENS = "vllm.v1.worker.gpu.input_batch._prepare_pos_seq_lens_kernel"
    PREPARE_PREFILL_INPUTS = "vllm.v1.worker.gpu.input_batch._prepare_prefill_inputs_kernel"
    NUM_NANS = "vllm.v1.worker.gpu.metrics.logits._num_nans_kernel"
    PREPARE_ROPE_POSITIONS = "vllm.v1.worker.gpu.mm.rope._prepare_rope_positions_kernel"
    FILL_NUM_ACCEPTED = "vllm.v1.worker.gpu.model_states.mamba_hybrid._fill_num_accepted_kernel"
    SCATTER_NUM_ACCEPTED = "vllm.v1.worker.gpu.model_states.mamba_hybrid._scatter_num_accepted_kernel"
    APPLY_PROMPT_EMBEDS = "vllm.v1.worker.gpu.model_states.prompt_embeds._apply_prompt_embeds_kernel"
    BAD_WORDS = "vllm.v1.worker.gpu.sample.bad_words._bad_words_kernel"
    BUILD_SHARD_PLAN = "vllm.v1.worker.gpu.sample.batch_shard._build_shard_plan_kernel"
    PACK_LOGPROBS = "vllm.v1.worker.gpu.sample.batch_shard._pack_logprobs_kernel"
    PACK_SAMPLER_OUTPUT = "vllm.v1.worker.gpu.sample.batch_shard._pack_sampler_output_kernel"
    UNPACK_GATHERED_OUTPUT = "vllm.v1.worker.gpu.sample.batch_shard._unpack_gathered_output_kernel"
    UNPACK_LOGPROBS = "vllm.v1.worker.gpu.sample.batch_shard._unpack_logprobs_kernel"
    GUMBEL_SAMPLE = "vllm.v1.worker.gpu.sample.gumbel._gumbel_sample_kernel"
    TEMPERATURE = "vllm.v1.worker.gpu.sample.gumbel._temperature_kernel"
    BIAS = "vllm.v1.worker.gpu.sample.logit_bias._bias_kernel"
    FILL_LOGPROB_TOKEN_IDS = "vllm.v1.worker.gpu.sample.logprob._fill_logprob_token_ids_kernel"
    RANKS = "vllm.v1.worker.gpu.sample.logprob._ranks_kernel"
    TOPK_LOG_SOFTMAX = "vllm.v1.worker.gpu.sample.logprob._topk_log_softmax_kernel"
    MIN_P = "vllm.v1.worker.gpu.sample.min_p._min_p_kernel"
    COMPACT_SAMPLING_MASK = "vllm.v1.worker.gpu.sample.output._compact_sampling_mask_kernel"
    BINCOUNT = "vllm.v1.worker.gpu.sample.penalties._bincount_kernel"
    PENALTIES = "vllm.v1.worker.gpu.sample.penalties._penalties_kernel"
    PROMPT_LOGPROBS_TOKEN_IDS = "vllm.v1.worker.gpu.sample.prompt_logprob._prompt_logprobs_token_ids_kernel"
    THINKING_BUDGET = "vllm.v1.worker.gpu.sample.thinking_budget._thinking_budget_kernel"
    UPDATE_COMMITTED_MARKER_CACHE = "vllm.v1.worker.gpu.sample.thinking_budget._update_committed_marker_cache_kernel"
    TRACE_REPLAY = "vllm.v1.worker.gpu.sample.trace_replay._trace_replay_kernel"
    REPEATED_CONTEXT_MASK = "vllm.v1.worker.gpu.sample.watermark._repeated_context_mask_kernel"
    ACCUMULATE = "vllm.v1.worker.gpu.spec_decode.acceptance_estimator._accumulate_kernel"
    LOCAL_MAX_SUMEXP = "vllm.v1.worker.gpu.spec_decode.acceptance_estimator._local_max_sumexp_kernel"
    PREDICT = "vllm.v1.worker.gpu.spec_decode.acceptance_estimator._predict_kernel"
    REFIT = "vllm.v1.worker.gpu.spec_decode.acceptance_estimator._refit_kernel"
    FLATTEN_SAMPLED = "vllm.v1.worker.gpu.spec_decode.rejection_sampler._flatten_sampled_kernel"
    GATHER_DRAFT_SAMPLED = "vllm.v1.worker.gpu.spec_decode.rejection_sampler._gather_draft_sampled_kernel"
    COMPUTE_CUMULATIVE_LOG_P = "vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils._compute_cumulative_log_p_kernel"
    COMPUTE_LOCAL_LOGITS_STATS = (
        "vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils._compute_local_logits_stats_kernel"
    )
    COMPUTE_LOCAL_RESIDUAL_MASS = (
        "vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils._compute_local_residual_mass_kernel"
    )
    INSERT_RESAMPLED = "vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils._insert_resampled_kernel"
    REJECTION = "vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils._rejection_kernel"
    RESAMPLE = "vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils._resample_kernel"
    PREPARE_DECODE_INPUTS = (
        "vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator._prepare_decode_inputs_kernel"
    )
    DRAFT_PREPARE_PREFILL_INPUTS = (
        "vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator._prepare_prefill_inputs_kernel"
    )
    UPDATE_DRAFT_INPUTS = "vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator._update_draft_inputs_kernel"
    APPLY_GRAMMAR_BITMASK = "vllm.v1.worker.gpu.structured_outputs._apply_grammar_bitmask_kernel"
    POSTPROCESS_MAMBA_FUSED = "vllm.v1.worker.mamba_utils.postprocess_mamba_fused_kernel"
    PRECOPY_MAMBA_ALIGN_FUSED = "vllm.v1.worker.mamba_utils.precopy_mamba_align_fused_kernel"
    PREPROCESS_MAMBA_ALIGN_FUSED = "vllm.v1.worker.mamba_utils.preprocess_mamba_align_fused_kernel"


BIT_WORD = 32
BITS_PER_BYTE = 8
UINT32_MASK = (1 << BIT_WORD) - 1
UINT16_MASK = (1 << 16) - 1
NEG_INF = float("-inf")

MURMUR_C1 = 0xCC9E2D51
MURMUR_C2 = 0x1B873593
MURMUR_ADD = 0xE6546B64
MURMUR_F1 = 0x85EBCA6B
MURMUR_F2 = 0xC2B2AE35
MURMUR_DOMAIN64 = 0x9E3779B9
DRAFT_NOISE_SALT = 1 << 30

PHILOX_ROUNDS = 10
PHILOX_A = 0xD2511F53
PHILOX_B = 0xCD9E8D57
PHILOX_KEY_A = 0x9E3779B9
PHILOX_KEY_B = 0xBB67AE85

RAND_MIN = 4.6566127342e-10
UNIFORM_HI_SCALE = 2.0 ** (-16)
UNIFORM_LO_SCALE = 2.0 ** (-32)
UNIFORM64_SCALE = 2.0 ** (-53)
LOG1P_SERIES_DEGREE = 8
LOG1P_SERIES_LIMIT = 0.25
LOG1P_MIN = 2.0 ** (-24)

RUNNER_FORCE_TOKEN_LOGIT = 1.0e9
