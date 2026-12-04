# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2018-2020 Philippe Tillet
# SPDX-FileCopyrightText: Copyright 2020-2022 OpenAI
# Derived from vLLM (Apache-2.0): the Triton kernels of vllm/v1/worker/gpu/sample/gumbel.py and
# vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py, rewritten in torch, and from Triton (MIT): philox_impl
# and uint_to_uniform_float of python/triton/language/random.py, which those kernels reach through tl.rand.
# Modified by Eagle AI Corp: torch operations on CPU tensors behind the argument list of each kernel.
# Notices and license texts: THIRD_PARTY_NOTICES.md and LICENSES/.
"""The counter-based random numbers of the sampling kernels and their Gumbel scores."""

import torch

from eagle_harness.vllm.runner_kernels.constants import (
    BIT_WORD,
    DRAFT_NOISE_SALT,
    LOG1P_MIN,
    LOG1P_SERIES_DEGREE,
    LOG1P_SERIES_LIMIT,
    MURMUR_ADD,
    MURMUR_C1,
    MURMUR_C2,
    MURMUR_DOMAIN64,
    MURMUR_F1,
    MURMUR_F2,
    PHILOX_A,
    PHILOX_B,
    PHILOX_KEY_A,
    PHILOX_KEY_B,
    PHILOX_ROUNDS,
    RAND_MIN,
    UINT16_MASK,
    UINT32_MASK,
    UNIFORM64_SCALE,
    UNIFORM_HI_SCALE,
    UNIFORM_LO_SCALE,
)
from eagle_harness.vllm.runner_kernels.utils import f32, fma32


def _rotl32(value, shift):
    return (value << shift | value >> BIT_WORD - shift) & UINT32_MASK


def _mix(h, key):
    key = key * MURMUR_C1 & UINT32_MASK
    key = _rotl32(key, 15)
    key = key * MURMUR_C2 & UINT32_MASK
    h = _rotl32(h ^ key, 13)
    return h * 5 + MURMUR_ADD & UINT32_MASK


def murmur3_hash32(seed, pos, offset, domain=0):
    seed = torch.as_tensor(seed, dtype=torch.int64)
    pos = torch.as_tensor(pos, dtype=torch.int64)
    offset = torch.as_tensor(offset, dtype=torch.int64) & UINT32_MASK
    h = torch.zeros_like(seed) ^ domain
    h = _mix(h, seed & UINT32_MASK)
    h = _mix(h, seed >> BIT_WORD & UINT32_MASK)
    h = _mix(h, pos & UINT32_MASK)
    h = _mix(h, offset) ^ 16
    h = (h ^ h >> 16) * MURMUR_F1 & UINT32_MASK
    h = (h ^ h >> 13) * MURMUR_F2 & UINT32_MASK
    return h ^ h >> 16


def murmur3_uniform32(seed, pos, offset):
    bits = murmur3_hash32(seed, pos, offset)
    hi = (bits >> 16).float() * UNIFORM_HI_SCALE
    lo = ((bits & UINT16_MASK).float() + 0.5) * UNIFORM_LO_SCALE
    return hi + lo


def murmur3_uniform64(seed, pos, offset):
    lo = murmur3_hash32(seed, pos, offset)
    hi = murmur3_hash32(seed, pos, offset, MURMUR_DOMAIN64)
    bits = hi << 21 | lo >> 11
    value = (bits.double() + 0.5) * UNIFORM64_SCALE
    return torch.where(value == 1.0, value - UNIFORM64_SCALE, value)


def philox_rand32(seed, offset, includes_zero=False):
    seed = torch.as_tensor(seed, dtype=torch.int64)
    offset = torch.as_tensor(offset, dtype=torch.int64)
    c0, c1 = (offset & UINT32_MASK, offset >> BIT_WORD & UINT32_MASK)
    c2, c3 = (torch.zeros_like(c0), torch.zeros_like(c0))
    k0, k1 = (seed & UINT32_MASK, seed >> BIT_WORD & UINT32_MASK)
    for _ in range(PHILOX_ROUNDS):
        prod0, prod2 = (c0 * PHILOX_A, c2 * PHILOX_B)
        c0 = prod2 >> BIT_WORD & UINT32_MASK ^ c1 ^ k0
        c2 = prod0 >> BIT_WORD & UINT32_MASK ^ c3 ^ k1
        c1, c3 = (prod2 & UINT32_MASK, prod0 & UINT32_MASK)
        k0 = k0 + PHILOX_KEY_A & UINT32_MASK
        k1 = k1 + PHILOX_KEY_B & UINT32_MASK
    signed = c0.to(torch.int32)
    value = torch.where(signed < 0, ~signed, signed).float() * RAND_MIN
    return value if includes_zero else value.clamp_min(RAND_MIN)


def log1p_neg_stable(value):
    polynomial = f32(1.0 / LOG1P_SERIES_DEGREE)
    for degree in range(LOG1P_SERIES_DEGREE - 1, 0, -1):
        polynomial = fma32(value, polynomial, 1.0 / degree)
    series = -value * polynomial
    direct = torch.log((1.0 - value).clamp_min(LOG1P_MIN))
    return torch.where(value < LOG1P_SERIES_LIMIT, series, direct)


def gumbel_scores(logits, keys, seed, pos, temp, is_drafting, use_fp64, apply_temperature):
    values = logits.float()
    if float(temp) != 0.0 and apply_temperature:
        values = values / temp
    if use_fp64:
        values = values.double()
    if float(temp) == 0.0:
        return values
    if is_drafting:
        pos = pos + DRAFT_NOISE_SALT
    if use_fp64:
        u = murmur3_uniform64(seed, pos, keys)
        noise = -torch.log(-torch.log(u))
    else:
        u = murmur3_uniform32(seed, pos, keys)
        noise = -torch.log(-log1p_neg_stable(u))
    return values + noise
