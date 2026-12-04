# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM (Apache-2.0): the Triton kernels of vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py,
# rewritten in torch.
# Modified by Eagle AI Corp: torch operations on CPU tensors behind the argument list of each kernel.
# Notices and license texts: THIRD_PARTY_NOTICES.md and LICENSES/.
"""The rejection sampler of speculative decoding."""

import torch

from eagle_harness.vllm.runner_kernels.constants import BIT_WORD, NEG_INF
from eagle_harness.vllm.runner_kernels.counter_random import gumbel_scores, philox_rand32
from eagle_harness.vllm.runner_kernels.rejection_utils import draft_row, global_lse
from eagle_harness.vllm.runner_kernels.utils import rows, blocks, f32, fma32, sum_tree


def _compute_local_logits_stats_kernel(
    target_local_argmax_ptr,
    target_local_argmax_stride,
    target_local_max_ptr,
    target_local_max_stride,
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    draft_local_max_ptr,
    draft_local_max_stride,
    draft_local_sumexp_ptr,
    draft_local_sumexp_stride,
    target_logits_ptr,
    target_logits_stride,
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    temp_ptr,
    vocab_size,
    num_speculative_steps,
    BLOCK_SIZE,
    HAS_DRAFT_LOGITS,
):
    target = rows(target_logits_ptr, target_logits_stride)
    argmax = rows(target_local_argmax_ptr, target_local_argmax_stride)
    tmax, tsum = (
        rows(target_local_max_ptr, target_local_max_stride),
        rows(target_local_sumexp_ptr, target_local_sumexp_stride),
    )
    dmax, dsum = (
        rows(draft_local_max_ptr, draft_local_max_stride),
        rows(draft_local_sumexp_ptr, draft_local_sumexp_stride),
    )
    for row in range(target_logits_ptr.shape[0]):
        step = int(expanded_local_pos_ptr[row])
        if step >= num_speculative_steps:
            continue
        req = int(expanded_idx_mapping_ptr[row])
        temp = temp_ptr[req].float()
        values = blocks(target[row, :vocab_size].float(), BLOCK_SIZE)
        maximum, index = values.max(dim=-1)
        tmax[row, : (vocab_size + BLOCK_SIZE - 1) // BLOCK_SIZE].copy_(maximum)
        if float(temp) == 0.0:
            argmax[row, : (vocab_size + BLOCK_SIZE - 1) // BLOCK_SIZE] = (
                index + torch.arange((vocab_size + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
            )
        else:
            sums = sum_tree(torch.exp(values - maximum[:, None]))
            tsum[row, : (vocab_size + BLOCK_SIZE - 1) // BLOCK_SIZE] = torch.where(maximum > NEG_INF, sums, 0.0)
            if HAS_DRAFT_LOGITS:
                draft = (
                    draft_row(
                        draft_logits_ptr, draft_logits_stride_0, draft_logits_stride_1, req, step, vocab_size
                    ).float()
                    / temp
                )
                values = blocks(draft, BLOCK_SIZE)
                maximum = values.max(dim=-1).values
                dmax[row, : (vocab_size + BLOCK_SIZE - 1) // BLOCK_SIZE].copy_(maximum)
                sums = sum_tree(torch.exp(values - maximum[:, None]))
                dsum[row, : (vocab_size + BLOCK_SIZE - 1) // BLOCK_SIZE] = torch.where(maximum > NEG_INF, sums, 0.0)


def _compute_cumulative_log_p_kernel(
    cumulative_log_p_ptr,
    target_logits_ptr,
    target_logits_stride,
    target_local_max_ptr,
    target_local_max_stride,
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    draft_sampled_ptr,
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_local_max_ptr,
    draft_local_max_stride,
    draft_local_sumexp_ptr,
    draft_local_sumexp_stride,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    temp_ptr,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS,
    HAS_DRAFT_LOGITS,
    *,
    num_warps=1,
):
    for req_row in range(cu_num_logits_ptr.shape[0] - 1):
        req = int(idx_mapping_ptr[req_row])
        temp = temp_ptr[req].float()
        if float(temp) == 0.0:
            continue
        start, end = map(int, cu_num_logits_ptr[req_row : req_row + 2])
        joint = f32(0)
        for row in range(start, end - 1):
            token = int(draft_sampled_ptr[row + 1])
            if token >= 0:
                tlse = global_lse(
                    target_local_max_ptr,
                    target_local_max_stride,
                    target_local_sumexp_ptr,
                    target_local_sumexp_stride,
                    row,
                    vocab_num_blocks,
                    PADDED_VOCAB_NUM_BLOCKS,
                )
                tp = rows(target_logits_ptr, target_logits_stride)[row, token].float() - tlse
                dp = f32(0)
                if HAS_DRAFT_LOGITS:
                    dlse = global_lse(
                        draft_local_max_ptr,
                        draft_local_max_stride,
                        draft_local_sumexp_ptr,
                        draft_local_sumexp_stride,
                        row,
                        vocab_num_blocks,
                        PADDED_VOCAB_NUM_BLOCKS,
                    )
                    dp = (
                        draft_row(
                            draft_logits_ptr, draft_logits_stride_0, draft_logits_stride_1, req, row - start, token + 1
                        )[token].float()
                        / temp
                        - dlse
                    )
                joint = (joint + (tp - dp)).clamp_max(0)
            cumulative_log_p_ptr[row] = joint


def _compute_local_residual_mass_kernel(
    local_residual_mass_ptr,
    local_residual_mass_stride,
    cumulative_log_p_ptr,
    target_logits_ptr,
    target_logits_stride,
    target_local_max_ptr,
    target_local_max_stride,
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_local_max_ptr,
    draft_local_max_stride,
    draft_local_sumexp_ptr,
    draft_local_sumexp_stride,
    draft_sampled_ptr,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    temp_ptr,
    vocab_size,
    num_speculative_steps,
    vocab_num_blocks,
    BLOCK_SIZE,
    PADDED_VOCAB_NUM_BLOCKS,
):
    residual = rows(local_residual_mass_ptr, local_residual_mass_stride)
    target = rows(target_logits_ptr, target_logits_stride)
    for row in range(target_logits_ptr.shape[0] - 1):
        step = int(expanded_local_pos_ptr[row])
        req = int(expanded_idx_mapping_ptr[row])
        temp = temp_ptr[req].float()
        if step == 0 or step >= num_speculative_steps or int(draft_sampled_ptr[row + 1]) < 0 or (float(temp) == 0.0):
            continue
        tlse = global_lse(
            target_local_max_ptr,
            target_local_max_stride,
            target_local_sumexp_ptr,
            target_local_sumexp_stride,
            row,
            vocab_num_blocks,
            PADDED_VOCAB_NUM_BLOCKS,
        )
        dlse = global_lse(
            draft_local_max_ptr,
            draft_local_max_stride,
            draft_local_sumexp_ptr,
            draft_local_sumexp_stride,
            row,
            vocab_num_blocks,
            PADDED_VOCAB_NUM_BLOCKS,
        )
        tp = torch.exp(target[row, :vocab_size].float() - tlse)
        draft = (
            draft_row(draft_logits_ptr, draft_logits_stride_0, draft_logits_stride_1, req, step, vocab_size).float()
            / temp
        )
        dp = torch.exp(draft - dlse)
        joint = cumulative_log_p_ptr[row - 1].float().exp()
        partial = fma32(joint, tp, -dp).clamp_min(0)
        residual[row, : (vocab_size + BLOCK_SIZE - 1) // BLOCK_SIZE] = sum_tree(blocks(partial, BLOCK_SIZE, 0.0))


def _rejection_kernel(
    sampled_ptr,
    sampled_stride,
    rejected_steps_ptr,
    target_rejected_logsumexp_ptr,
    draft_rejected_logsumexp_ptr,
    target_logits_ptr,
    target_logits_stride,
    target_local_argmax_ptr,
    target_local_argmax_stride,
    target_local_max_ptr,
    target_local_max_stride,
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    draft_sampled_ptr,
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_local_max_ptr,
    draft_local_max_stride,
    draft_local_sumexp_ptr,
    draft_local_sumexp_stride,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    temp_ptr,
    seed_ptr,
    pos_ptr,
    synthetic_conditional_rates_ptr,
    cumulative_log_p_ptr,
    local_residual_mass_ptr,
    local_residual_mass_stride,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS,
    HAS_DRAFT_LOGITS,
    SYNTHETIC_MODE,
    USE_BLOCK_VERIFICATION,
    *,
    num_warps=1,
):
    sampled = rows(sampled_ptr, sampled_stride)
    target = rows(target_logits_ptr, target_logits_stride)
    for batch in range(cu_num_logits_ptr.shape[0] - 1):
        req = int(idx_mapping_ptr[batch])
        start, end = map(int, cu_num_logits_ptr[batch : batch + 2])
        seed, temp = (int(seed_ptr[req]), temp_ptr[req].float())
        greedy = float(temp) == 0.0
        accepted_length = 0
        tlse, dlse = (f32(0), f32(0))
        verifying = True
        for step in range(end - start - 1):
            row = start + step
            draft_token = int(draft_sampled_ptr[row + 1])
            valid = draft_token >= 0
            token = max(0, draft_token)
            if not greedy:
                verifying = verifying and valid
            if not verifying:
                continue
            step_seed = seed ^ step << BIT_WORD if USE_BLOCK_VERIFICATION else seed
            u = philox_rand32(step_seed, int(pos_ptr[row]))
            if greedy:
                maxima = rows(target_local_max_ptr, target_local_max_stride)[row, :vocab_num_blocks]
                maxima = torch.where(maxima.isnan(), NEG_INF, maxima)
                block = int(maxima.argmax())
                choice = int(rows(target_local_argmax_ptr, target_local_argmax_stride)[row, block])
                accepted = bool(u < synthetic_conditional_rates_ptr[step]) if SYNTHETIC_MODE else choice == token
                accepted = accepted and valid
                verifying = accepted
                accepted_length += accepted
                sampled[batch, step] = token if accepted else choice
            elif USE_BLOCK_VERIFICATION:
                joint = cumulative_log_p_ptr[row].float().exp()
                next_token = int(draft_sampled_ptr[row + 2]) if row + 2 < end else -1
                if next_token >= 0:
                    if HAS_DRAFT_LOGITS:
                        partials = rows(local_residual_mass_ptr, local_residual_mass_stride)[row + 1, :vocab_num_blocks]
                        mass = sum_tree(blocks(partials, PADDED_VOCAB_NUM_BLOCKS, 0.0)).squeeze()
                    else:
                        next_lse = global_lse(
                            target_local_max_ptr,
                            target_local_max_stride,
                            target_local_sumexp_ptr,
                            target_local_sumexp_stride,
                            row + 1,
                            vocab_num_blocks,
                            PADDED_VOCAB_NUM_BLOCKS,
                        )
                        mass = joint * (1.0 - torch.exp(target[row + 1, next_token].float() - next_lse))
                    denom = mass + 1.0 - joint
                    threshold = mass / denom if float(denom) > 0 else f32(1)
                else:
                    threshold = joint
                if bool(u <= threshold):
                    accepted_length = step + 1
                sampled[batch, step] = token
            else:
                tlse = global_lse(
                    target_local_max_ptr,
                    target_local_max_stride,
                    target_local_sumexp_ptr,
                    target_local_sumexp_stride,
                    row,
                    vocab_num_blocks,
                    PADDED_VOCAB_NUM_BLOCKS,
                )
                tp = target[row, token].float() - tlse
                dp = f32(0)
                if HAS_DRAFT_LOGITS:
                    dlse = global_lse(
                        draft_local_max_ptr,
                        draft_local_max_stride,
                        draft_local_sumexp_ptr,
                        draft_local_sumexp_stride,
                        row,
                        vocab_num_blocks,
                        PADDED_VOCAB_NUM_BLOCKS,
                    )
                    dp = (
                        draft_row(draft_logits_ptr, draft_logits_stride_0, draft_logits_stride_1, req, step, token + 1)[
                            token
                        ].float()
                        / temp
                        - dlse
                    )
                accepted = (
                    bool(u < synthetic_conditional_rates_ptr[step]) if SYNTHETIC_MODE else bool(tp > u.log() + dp)
                )
                verifying = accepted
                accepted_length += accepted
                sampled[batch, step] = token
        rejected_steps_ptr[batch] = accepted_length
        if USE_BLOCK_VERIFICATION and (not greedy) and (accepted_length < end - start - 1):
            row = start + accepted_length
            tlse = global_lse(
                target_local_max_ptr,
                target_local_max_stride,
                target_local_sumexp_ptr,
                target_local_sumexp_stride,
                row,
                vocab_num_blocks,
                PADDED_VOCAB_NUM_BLOCKS,
            )
            if HAS_DRAFT_LOGITS:
                dlse = global_lse(
                    draft_local_max_ptr,
                    draft_local_max_stride,
                    draft_local_sumexp_ptr,
                    draft_local_sumexp_stride,
                    row,
                    vocab_num_blocks,
                    PADDED_VOCAB_NUM_BLOCKS,
                )
        target_rejected_logsumexp_ptr[batch] = tlse
        draft_rejected_logsumexp_ptr[batch] = dlse


def _resample_kernel(
    resampled_local_argmax_ptr,
    resampled_local_argmax_stride,
    resampled_local_max_ptr,
    resampled_local_max_stride,
    target_logits_ptr,
    target_logits_stride,
    target_rejected_logsumexp_ptr,
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_rejected_logsumexp_ptr,
    rejected_step_ptr,
    cu_num_logits_ptr,
    expanded_idx_mapping_ptr,
    draft_sampled_ptr,
    temp_ptr,
    seed_ptr,
    pos_ptr,
    cumulative_log_p_ptr,
    contexts_ptr,
    contexts_stride,
    watermarking_ptr,
    watermarking_skip_mask_ptr,
    watermark_key_0,
    watermark_key_1,
    vocab_size,
    BLOCK_SIZE,
    HAS_DRAFT_LOGITS,
    USE_FP64,
    USE_BLOCK_VERIFICATION,
    CONTEXT_WIDTH,
    WATERMARK,
    DEDUPLICATE_CONTEXTS,
):
    if WATERMARK or DEDUPLICATE_CONTEXTS:
        raise NotImplementedError("The harness speculative method does not support watermarking.")
    target = rows(target_logits_ptr, target_logits_stride)
    maxima = rows(resampled_local_max_ptr, resampled_local_max_stride)
    indices = rows(resampled_local_argmax_ptr, resampled_local_argmax_stride)
    keys = torch.arange(vocab_size)
    for batch in range(cu_num_logits_ptr.shape[0] - 1):
        step = int(rejected_step_ptr[batch])
        start, end = map(int, cu_num_logits_ptr[batch : batch + 2])
        row = start + step
        req = int(expanded_idx_mapping_ptr[row])
        temp = temp_ptr[req].float()
        bonus = row == end - 1
        if float(temp) == 0.0 and (not bonus):
            continue
        token = int(draft_sampled_ptr[row + 1]) if not bonus else 0
        values = target[row, :vocab_size].float()
        if not bonus and token >= 0:
            if HAS_DRAFT_LOGITS:
                draft = (
                    draft_row(
                        draft_logits_ptr, draft_logits_stride_0, draft_logits_stride_1, req, step, vocab_size
                    ).float()
                    / temp
                )
                tp = values - target_rejected_logsumexp_ptr[batch]
                if USE_BLOCK_VERIFICATION and step:
                    tp = tp + cumulative_log_p_ptr[row - 1].float()
                dp = draft - draft_rejected_logsumexp_ptr[batch]
                ratio = torch.exp(dp - tp)
                values = torch.where(ratio < 1.0, tp + torch.log1p(-ratio), NEG_INF)
            else:
                values = torch.where(keys != token, values, NEG_INF)
        scores = gumbel_scores(values, keys, int(seed_ptr[req]), int(pos_ptr[row]), temp, False, USE_FP64, False)
        value, index = blocks(scores, BLOCK_SIZE).max(dim=-1)
        maxima[batch, : (vocab_size + BLOCK_SIZE - 1) // BLOCK_SIZE].copy_(value)
        indices[batch, : (vocab_size + BLOCK_SIZE - 1) // BLOCK_SIZE] = (
            index + torch.arange((vocab_size + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
        )


def _insert_resampled_kernel(
    sampled_ptr,
    sampled_stride,
    num_sampled_ptr,
    resampled_local_argmax_ptr,
    resampled_local_argmax_stride,
    resampled_local_max_ptr,
    resampled_local_max_stride,
    resample_num_blocks,
    cu_num_logits_ptr,
    expanded_idx_mapping_ptr,
    temp_ptr,
    PADDED_RESAMPLE_NUM_BLOCKS,
):
    sampled = rows(sampled_ptr, sampled_stride)
    maxima = rows(resampled_local_max_ptr, resampled_local_max_stride)
    indices = rows(resampled_local_argmax_ptr, resampled_local_argmax_stride)
    for batch in range(cu_num_logits_ptr.shape[0] - 1):
        count = int(num_sampled_ptr[batch])
        start, end = map(int, cu_num_logits_ptr[batch : batch + 2])
        row = start + count
        req = int(expanded_idx_mapping_ptr[row])
        num_sampled_ptr[batch] = count + 1
        if float(temp_ptr[req]) == 0.0 and row != end - 1:
            continue
        values = maxima[batch, :resample_num_blocks]
        values = torch.where(values.isnan(), NEG_INF, values)
        sampled[batch, count] = indices[batch, values.argmax()]
