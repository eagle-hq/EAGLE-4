# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM (Apache-2.0): the Triton kernels of vllm/v1/worker/gpu/sample/thinking_budget.py, rewritten in
# torch.
# Modified by Eagle AI Corp: torch operations on CPU tensors behind the argument list of each kernel.
# Notices and license texts: THIRD_PARTY_NOTICES.md and LICENSES/.
"""The thinking budget of a request."""

import torch

from eagle_harness.vllm.runner_kernels.constants import RUNNER_FORCE_TOKEN_LOGIT
from eagle_harness.vllm.runner_kernels.utils import rows


def _last_marker(tokens, marker, begin, end, previous):
    width = marker.numel()
    stop = min(end, tokens.numel() - width + 1)
    if stop <= begin:
        return previous
    matches = (tokens.unfold(0, width, 1)[begin:stop] == marker).all(dim=1).nonzero().flatten()
    return begin + int(matches[-1]) if matches.numel() else previous


def _update_committed_marker_cache_kernel(
    req_ids_ptr,
    thinking_token_budget_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    total_len_ptr,
    cached_last_start_ptr,
    cached_last_end_ptr,
    cached_scan_pos_ptr,
    reasoning_start_token_ids_ptr,
    natural_reasoning_end_token_ids_ptr,
    START_LEN,
    NATURAL_END_LEN,
    MAX_LEN,
    BLOCK,
):
    tokens = rows(all_token_ids_ptr, all_token_ids_stride)
    for req in req_ids_ptr.tolist():
        if int(thinking_token_budget_ptr[req]) < 0:
            continue
        length = int(total_len_ptr[req])
        scan = int(cached_scan_pos_ptr[req])
        start, end = int(cached_last_start_ptr[req]), int(cached_last_end_ptr[req])
        if scan > length:
            scan, start, end = 0, -1, -1
        history = tokens[req, :length]
        if scan == 0 and start < 0 and end < 0:
            hi = length
            while hi > 0 and start < 0 and end < 0:
                lo = max(0, hi - BLOCK)
                start = _last_marker(history, reasoning_start_token_ids_ptr[:START_LEN], lo, hi, -1)
                end = _last_marker(history, natural_reasoning_end_token_ids_ptr[:NATURAL_END_LEN], lo, hi, -1)
                hi = lo
        else:
            start = _last_marker(history, reasoning_start_token_ids_ptr[:START_LEN], scan, length, start)
            end = _last_marker(history, natural_reasoning_end_token_ids_ptr[:NATURAL_END_LEN], scan, length, end)
        cached_last_start_ptr[req] = start
        cached_last_end_ptr[req] = end
        cached_scan_pos_ptr[req] = max(0, length - MAX_LEN + 1)


def _thinking_budget_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    thinking_token_budget_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    total_len_ptr,
    input_ids_ptr,
    expanded_local_pos_ptr,
    cached_last_start_ptr,
    cached_last_end_ptr,
    reasoning_start_token_ids_ptr,
    natural_reasoning_end_token_ids_ptr,
    reasoning_end_token_ids_ptr,
    START_LEN,
    NATURAL_END_LEN,
    END_LEN,
):
    logits = rows(logits_ptr, logits_stride)
    tokens = rows(all_token_ids_ptr, all_token_ids_stride)
    for row in range(logits_ptr.shape[0]):
        req = int(expanded_idx_mapping_ptr[row])
        budget = int(thinking_token_budget_ptr[req])
        if budget < 0:
            continue
        pos = int(expanded_local_pos_ptr[row])
        total = int(total_len_ptr[req])
        history = torch.cat((tokens[req, :total], input_ids_ptr[row - pos + 1 : row + 1]))
        start = _last_marker(
            history,
            reasoning_start_token_ids_ptr[:START_LEN],
            max(0, total - START_LEN + 1),
            history.numel(),
            int(cached_last_start_ptr[req]),
        )
        end = _last_marker(
            history,
            natural_reasoning_end_token_ids_ptr[:NATURAL_END_LEN],
            max(0, total - NATURAL_END_LEN + 1),
            history.numel(),
            int(cached_last_end_ptr[req]),
        )
        if start < 0 or start <= end or history.numel() - start - START_LEN < budget:
            continue
        prefix = 0
        for length in range(1, min(END_LEN, history.numel() + 1)):
            if torch.equal(history[-length:], reasoning_end_token_ids_ptr[:length]):
                prefix = length
        logits[row, int(reasoning_end_token_ids_ptr[prefix])] = RUNNER_FORCE_TOKEN_LOGIT
