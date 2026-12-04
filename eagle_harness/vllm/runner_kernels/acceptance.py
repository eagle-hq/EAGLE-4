# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM (Apache-2.0): the Triton kernels of vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py,
# rewritten in torch.
# Modified by Eagle AI Corp: torch operations on CPU tensors behind the argument list of each kernel.
# Notices and license texts: THIRD_PARTY_NOTICES.md and LICENSES/.
"""The acceptance estimator of speculative decoding."""

import torch

from eagle_harness.vllm.runner_kernels.utils import rows, blocks, sum_tree, fma32


def _accumulate_kernel(
    info_ptr,
    grad_ptr,
    idx_mapping_ptr,
    num_sampled_ptr,
    num_rejected_ptr,
    features_ptr,
    features_stride,
    pred_ptr,
    pred_stride,
    counts_ptr,
    num_reqs,
    BLOCK_R,
    *,
    num_warps=1,
):
    features = rows(features_ptr, features_stride)
    predictions = rows(pred_ptr, pred_stride)
    info = info_ptr.view(-1, 3)
    grad = grad_ptr.view(-1, 2)
    requests = idx_mapping_ptr[:num_reqs].long()
    accepted = (num_sampled_ptr[:num_reqs] - 1).clamp_min(0)
    admitted = accepted + num_rejected_ptr[:num_reqs]
    for step in range(counts_ptr.numel()):
        observed = (step <= accepted) & (step < admitted)
        feature = features[requests, step].float()
        pred = predictions[requests, step].float()
        weight = torch.where(observed, pred * (1.0 - pred), 0.0)
        residual = torch.where(observed, (step < accepted).float() - pred, 0.0)

        def reduce(value):
            return sum_tree(blocks(value, BLOCK_R, 0.0)).sum()

        info[step, 0] += reduce(weight * feature * feature)
        info[step, 1] += reduce(weight * feature)
        info[step, 2] += reduce(weight)
        grad[step, 0] += reduce(residual * feature)
        grad[step, 1] += reduce(residual)
        counts_ptr[step] += observed.sum()


def _refit_kernel(
    slope_ptr,
    intercepts_ptr,
    info_ptr,
    info_row_stride,
    grad_ptr,
    grad_row_stride,
    counts_ptr,
    NUM_SPECULATIVE_STEPS,
    L2,
    DAMPING,
    BLOCK,
):
    info = rows(info_ptr, info_row_stride)[:NUM_SPECULATIVE_STEPS]
    grad = rows(grad_ptr, grad_row_stride)[:NUM_SPECULATIVE_STEPS]
    counts = counts_ptr[:NUM_SPECULATIVE_STEPS]

    def reduce(value):
        return sum_tree(blocks(value, BLOCK, 0.0)).squeeze()

    a, b, c = info[:, 0], info[:, 1], info[:, 2] + L2
    step = (reduce(grad[:, 0]) - reduce(b * grad[:, 1] / c)) / (reduce(a) + L2 - reduce(b * b / c))
    total = reduce(counts)
    step *= total / (total + DAMPING)
    step = torch.where(step.isnan() | (slope_ptr.squeeze() + step < 0), 0.0, step)
    slope_ptr.add_(step)
    shift = (grad[:, 1] - b * step) / c
    shift *= counts / (counts + DAMPING)
    intercepts_ptr[:NUM_SPECULATIVE_STEPS].add_(torch.where(shift.isnan(), 0.0, shift))
    info.zero_()
    grad.zero_()
    counts.zero_()


def _local_max_sumexp_kernel(
    local_max_ptr,
    local_max_stride,
    local_sumexp_ptr,
    local_sumexp_stride,
    logits_ptr,
    logits_stride,
    idx_mapping_ptr,
    idx_mapping_stride,
    temperature_ptr,
    num_tokens,
    vocab_size,
    BLOCK_SIZE,
):
    logits = rows(logits_ptr, logits_stride)
    maxima, sums = rows(local_max_ptr, local_max_stride), rows(local_sumexp_ptr, local_sumexp_stride)
    mapping = idx_mapping_ptr.as_strided((num_tokens,), (idx_mapping_stride,))
    count = (vocab_size + BLOCK_SIZE - 1) // BLOCK_SIZE
    for row in range(num_tokens):
        req = int(mapping[row])
        if req < 0:
            maxima[row, :count] = -float("inf")
            sums[row, :count] = 0
            continue
        temp = float(temperature_ptr[req])
        values = blocks(logits[row, :vocab_size].float() / (temp if temp > 0 else 1.0), BLOCK_SIZE)
        maximum = values.max(dim=1).values
        partial = sum_tree(torch.exp(values - maximum[:, None]))
        maxima[row, :count] = maximum
        sums[row, :count] = torch.where(maximum > -float("inf"), partial, 0.0)


def _predict_kernel(
    features_ptr,
    features_stride,
    pred_ptr,
    pred_stride,
    conf_ptr,
    conf_stride,
    slope_ptr,
    intercepts_ptr,
    local_max_ptr,
    local_max_stride,
    local_sumexp_ptr,
    local_sumexp_stride,
    idx_mapping_ptr,
    idx_mapping_stride,
    step_ptr,
    num_tokens,
    vocab_num_blocks,
    per_token_step,
    NUM_SPECULATIVE_STEPS,
    MAX_LOG_ODDS,
    PADDED_VOCAB_NUM_BLOCKS,
):
    maxima, sums = rows(local_max_ptr, local_max_stride), rows(local_sumexp_ptr, local_sumexp_stride)
    features, pred, conf = rows(features_ptr, features_stride), rows(pred_ptr, pred_stride), rows(conf_ptr, conf_stride)
    mapping = idx_mapping_ptr.as_strided((num_tokens,), (idx_mapping_stride,))
    for row in range(num_tokens):
        req = int(mapping[row])
        if req < 0:
            continue
        step = int(step_ptr[row]) if per_token_step else int(step_ptr)
        batch = row // NUM_SPECULATIVE_STEPS if per_token_step else row
        maximum = maxima[row, :vocab_num_blocks]
        partial = sums[row, :vocab_num_blocks] * torch.exp(maximum - maximum.max())
        total = sum_tree(blocks(partial, PADDED_VOCAB_NUM_BLOCKS, 0.0)).squeeze()
        feature = -(total - 1.0).clamp_min(0).log()
        feature = feature.clamp(-MAX_LOG_ODDS, MAX_LOG_ODDS)
        prob = torch.sigmoid(fma32(slope_ptr.squeeze(), feature, intercepts_ptr[step]))
        features[req, step] = feature
        pred[req, step] = prob
        conf[batch, step] = prob
