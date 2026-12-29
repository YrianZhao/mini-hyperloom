"""Fused AWQ W4 repacking. Load eight packed rows and emit eight packed columns.

Input [K, N/8] is int32 with even output columns before odd columns in each word.
Output [K/8, N] packs consecutive input rows in little-nibble order. The existing
vLLM Marlin packer still prepares its own inference tiles after this conversion.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _weights(src, dst, words, cols, BLOCK: tl.constexpr):
    # Each output word is written once. Adjacent lanes reuse an input word.
    target = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = target < words
    col = target % cols
    tile = target // cols
    start = tile * cols + col // 8
    source_shift = ((col & 1) * 16 + ((col & 7) // 2) * 4).to(tl.uint32)
    packed = tl.full((BLOCK,), 0, tl.uint32)
    for row in tl.static_range(8):
        data = tl.load(src + start + row * (cols // 8), mask=valid, other=0).to(
            tl.uint32
        )
        piece = (data >> source_shift) & 15
        packed = packed | (piece << (4 * row)).to(tl.uint32)
    tl.store(dst + target, packed.to(tl.int32, bitcast=True), mask=valid)


@triton.jit
def _zeros(src, dst, words, groups, packed_cols, BLOCK: tl.constexpr):
    # One 32-bit word contains all eight output values for a single group.
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < words
    data = tl.load(src + idx, mask=valid, other=0).to(tl.uint32)
    packed = tl.full((BLOCK,), 0, tl.uint32)
    for col in tl.static_range(8):
        lane = col // 2 + (col % 2) * 4
        next_value = (data >> (lane * 4)) & 15
        packed = packed | (next_value << (col * 4)).to(tl.uint32)
    out = (idx % packed_cols) * groups + idx // packed_cols
    tl.store(dst + out, packed.to(tl.int32, bitcast=True), mask=valid)


def repack(qw, qz):
    if (
        qw.dtype != torch.int32
        or qz.dtype != torch.int32
        or not qw.is_cuda
        or qw.device != qz.device
        or not qw.is_contiguous()
        or not qz.is_contiguous()
        or qw.ndim != 2
        or not 0 < qw.numel() < 2**31
    ):
        raise ValueError("requires contiguous CUDA int32 AWQ tensors")
    k, c = qw.shape
    n = c * 8
    if k % 128 or qz.shape != (k // 128, c):
        raise ValueError("expected complete groups of 128")
    w = torch.empty((k // 8, n), device=qw.device, dtype=torch.int32)
    z = torch.empty((c, k // 128), device=qw.device, dtype=torch.int32)
    block = 256
    _weights[(triton.cdiv(w.numel(), block),)](qw, w, w.numel(), n, BLOCK=block)
    _zeros[(triton.cdiv(z.numel(), block),)](qz, z, z.numel(), k // 128, c, BLOCK=block)
    return w, z


def convert(layer, w_q_name, w_zp_name, size_bits):
    from vllm.model_executor.parameter import PackedvLLMParameter

    if (w_q_name, w_zp_name, size_bits) != ("qweight", "qzeros", 4):
        raise ValueError("unexpected weight layout")
    w, z = repack(layer.qweight.data, layer.qzeros.data)

    def immutable(*args, **kwargs):
        raise RuntimeError("live weight reloading is disabled")

    config = {"packed_factor": 8, "packed_dim": 0, "weight_loader": immutable}
    layer.qweight = PackedvLLMParameter(data=w, input_dim=0, output_dim=1, **config)
    layer.qzeros = PackedvLLMParameter(data=z, input_dim=1, output_dim=0, **config)
