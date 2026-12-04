# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM (Apache-2.0): the Triton kernels of vllm/v1/worker/gpu/sample/watermark.py, rewritten in torch.
# Modified by Eagle AI Corp: torch operations on CPU tensors behind the argument list of each kernel.
# Notices and license texts: THIRD_PARTY_NOTICES.md and LICENSES/.
"""The watermark's mask of repeated contexts."""

import torch

from eagle_harness.vllm.runner_kernels.utils import rows


def _repeated_context_mask_kernel(
    output_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    req_indices_ptr,
    prompt_lens_ptr,
    total_lens_ptr,
    history_offsets_ptr,
    history_offsets_stride,
    contexts_ptr,
    context_stride,
    local_positions_ptr,
    prior_contexts_ptr,
    prior_contexts_stride_0,
    prior_contexts_stride_1,
    steps_ptr,
    steps_stride,
    enabled_ptr,
    CONTEXT_WIDTH,
    NUM_SPECULATIVE_STEPS,
    MAX_HISTORY,
    INCLUDE_PROMPT,
    SKIP_PARTIAL_CONTEXT,
    HAS_HISTORY_OFFSETS,
    SPECULATIVE_CONTEXTS,
    DRAFT_CONTEXTS,
    BLOCK,
):
    tokens = rows(all_token_ids_ptr, all_token_ids_stride)
    contexts = rows(contexts_ptr, context_stride)
    for row in range(req_indices_ptr.shape[0]):
        req = int(req_indices_ptr[row])
        if req < 0:
            output_ptr[row] = False
            continue
        prompt, total = int(prompt_lens_ptr[req]), int(total_lens_ptr[req])
        if SKIP_PARTIAL_CONTEXT and total - prompt < CONTEXT_WIDTH:
            output_ptr[row] = True
            continue
        start = 0 if INCLUDE_PROMPT else prompt
        history = tokens[req, start:total]
        offset = (
            int(history_offsets_ptr.as_strided((req_indices_ptr.numel(),), (history_offsets_stride,))[row])
            if HAS_HISTORY_OFFSETS
            else 0
        )
        lo = max(0, history.numel() - max(0, MAX_HISTORY - offset)) if MAX_HISTORY > 0 else 0
        padded = torch.cat((history.new_full((CONTEXT_WIDTH,), -1), history))
        windows = padded.unfold(0, CONTEXT_WIDTH, 1)[lo : history.numel()]
        context = contexts[row, :CONTEXT_WIDTH]
        repeated = bool((windows == context).all(dim=1).any())
        if SPECULATIVE_CONTEXTS:
            pos = int(local_positions_ptr[row])
            repeated |= INCLUDE_PROMPT and bool((context < 0).any())
            for distance in range(1, min(NUM_SPECULATIVE_STEPS, pos, row) + 1):
                prior = row - distance
                if MAX_HISTORY > 0 and distance > MAX_HISTORY:
                    continue
                repeated |= (
                    int(req_indices_ptr[prior]) == req
                    and int(local_positions_ptr[prior]) + distance == pos
                    and torch.equal(contexts[prior, :CONTEXT_WIDTH], context)
                )
        if DRAFT_CONTEXTS:
            step = int(steps_ptr.as_strided((req_indices_ptr.numel(),), (steps_stride,))[row])
            prior = prior_contexts_ptr.as_strided(
                (req_indices_ptr.numel(), NUM_SPECULATIVE_STEPS, CONTEXT_WIDTH),
                (prior_contexts_stride_0, prior_contexts_stride_1, 1),
            )
            begin = max(0, step - MAX_HISTORY) if MAX_HISTORY > 0 else 0
            repeated |= INCLUDE_PROMPT and bool((context < 0).any())
            repeated |= bool((prior[row, begin:step] == context).all(dim=1).any())
            prior[row, step].copy_(context)
        output_ptr[row] = repeated
