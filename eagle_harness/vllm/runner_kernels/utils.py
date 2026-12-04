# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""Strided views of the launch arguments and the fp32 arithmetic the kernels share."""

import ctypes

import torch


def vector(tensor):
    return tensor.as_strided((tensor.numel(),), (1,))


def rows(tensor, stride):
    stride = int(stride)
    available = tensor.untyped_storage().nbytes() // tensor.element_size() - tensor.storage_offset()
    count = tensor.shape[0] if tensor.ndim > 1 else (available + stride - 1) // stride
    # Plain decoding hands over a draft table without columns, whose storage is empty.
    width = max(0, min(stride, available - (count - 1) * stride))
    return tensor.as_strided((count, width), (stride, 1))


def blocks(values, size, fill=float("-inf")):
    count = (values.numel() + size - 1) // size
    padded = values.new_full((count * size,), fill)
    padded[: values.numel()].copy_(values)
    return padded.view(count, size)


def f32(value):
    return torch.as_tensor(value, dtype=torch.float32)


def fma32(a, b, c):
    return (f32(a).double() * f32(b).double() + f32(c).double()).float()


def sum_tree(values):
    values = values.clone()
    width = values.shape[-1]
    while width > 1:
        width //= 2
        values = values[..., :width] + values[..., width : 2 * width]
    return values.squeeze(-1)


def int32_pointer(address, length):
    """View the live CPU allocation through the launch's bounded element range."""
    if length == 0:
        return torch.empty(0, dtype=torch.int32)
    buffer = (ctypes.c_int32 * length).from_address(int(address))
    return torch.frombuffer(buffer, dtype=torch.int32)


def cpu_pointer(address, length, dtype):
    """View the element range carried by an engine CPU pointer table."""
    if length == 0:
        return torch.empty(0, dtype=dtype)
    size = torch.empty((), dtype=dtype).element_size()
    buffer = (ctypes.c_ubyte * (length * size)).from_address(int(address))
    return torch.frombuffer(buffer, dtype=dtype)
