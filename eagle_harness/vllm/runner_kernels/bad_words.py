# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM (Apache-2.0): the Triton kernels of vllm/v1/worker/gpu/sample/bad_words.py, rewritten in torch.
# Modified by Eagle AI Corp: torch operations on CPU tensors behind the argument list of each kernel.
# Notices and license texts: THIRD_PARTY_NOTICES.md and LICENSES/.
"""The mask of a request's bad words."""

import torch

from eagle_harness.vllm.runner_kernels.constants import NEG_INF
from eagle_harness.vllm.runner_kernels.utils import rows


def _bad_words_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    bad_word_token_ids_ptr,
    bad_word_token_ids_stride,
    bad_word_offsets_ptr,
    bad_word_offsets_stride,
    num_bad_words_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    prompt_len_ptr,
    total_len_ptr,
    input_ids_ptr,
    expanded_local_pos_ptr,
):
    logits = rows(logits_ptr, logits_stride)
    words = rows(bad_word_token_ids_ptr, bad_word_token_ids_stride)
    offsets = rows(bad_word_offsets_ptr, bad_word_offsets_stride)
    tokens = rows(all_token_ids_ptr, all_token_ids_stride)
    for row in range(logits_ptr.shape[0]):
        req = int(expanded_idx_mapping_ptr[row])
        pos = int(expanded_local_pos_ptr[row])
        prompt, total = (int(prompt_len_ptr[req]), int(total_len_ptr[req]))
        history = torch.cat((tokens[req, prompt:total], input_ids_ptr[row - pos + 1 : row + 1]))
        for word in range(int(num_bad_words_ptr[req])):
            start, end = map(int, offsets[req, word : word + 2])
            prefix = words[req, start : end - 1]
            count = prefix.numel()
            if count <= history.numel() and (not count or torch.equal(prefix, history[-count:])):
                logits[row, int(words[req, end - 1])] = NEG_INF
