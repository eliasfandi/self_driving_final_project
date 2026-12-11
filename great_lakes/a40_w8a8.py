"""Fused W8A8 linear layer for the A40, written in Triton.

Eager TorchAO quantizes the activations, multiplies and rescales in separate
steps, which is slower than BF16 on this GPU. Here the activations are quantized
in one kernel and the INT8 matmul, rescale and bias in a second one. Rounding
follows TorchAO 0.5 so that both paths give the same result.
"""
import math

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _quant_rows(X, Q, S, K: tl.constexpr, SXM: tl.constexpr, SXK: tl.constexpr,
                BLOCK: tl.constexpr, BF: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    px = X + row * SXM
    pq = Q + row * K
    dtype = X.dtype.element_ty
    # One program per row. Rows that fit in a block are only loaded once.
    if K <= BLOCK:
        x = tl.load(px + col.to(tl.int64) * SXK, col < K, other=0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=0)
    else:
        mx = tl.full((BLOCK,), 0, tl.float32)
        for i in range(tl.cdiv(K, BLOCK)):
            c = i * BLOCK + col
            xpart = tl.load(px + c.to(tl.int64) * SXK, c < K, other=0).to(tl.float32)
            mx = tl.maximum(mx, tl.abs(xpart))
        amax = tl.max(mx, axis=0)

    # TorchAO computes the scale in the input dtype, so round the same way.
    s = (amax * (1.0 / 127.0)).to(dtype).to(tl.float32)
    s = tl.maximum(s, 1.0e-5).to(dtype).to(tl.float32)
    tl.store(S + row, s)
    inv = libdevice.rcp_rn(s)
    if BF:
        inv = inv.to(tl.bfloat16).to(tl.float32)
    if K <= BLOCK:
        v = x * inv
        if BF:
            v = v.to(tl.bfloat16).to(tl.float32)
        q = tl.minimum(127., tl.maximum(-127., libdevice.rint(v))).to(tl.int8)
        tl.store(pq + col, q, col < K)
    else:
        for i in range(tl.cdiv(K, BLOCK)):
            c = i * BLOCK + col
            v = tl.load(px + c.to(tl.int64) * SXK, c < K, other=0).to(tl.float32) * inv
            if BF:
                v = v.to(tl.bfloat16).to(tl.float32)
            q = tl.minimum(127., tl.maximum(-127., libdevice.rint(v))).to(tl.int8)
            tl.store(pq + c, q, c < K)


@triton.jit
def _w8a8(A, W, SA, SW, BIAS, Y, M: tl.constexpr, N: tl.constexpr,
          K: tl.constexpr, SW_STRIDE: tl.constexpr, BIAS_STRIDE: tl.constexpr,
          BF: tl.constexpr, HAS_BIAS: tl.constexpr, BM: tl.constexpr,
          BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr):
    pid = tl.program_id(0)
    gm, gn = tl.cdiv(M, BM), tl.cdiv(N, BN)
    width = GROUP * gn
    first = (pid // width) * GROUP
    size = tl.minimum(gm - first, GROUP)
    within = pid % width
    m = (first + within % size) * BM + tl.arange(0, BM)
    n = (within // size) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    # Partial tiles reread row/column 0 and mask the store.
    am = m
    wn = n
    if M % BM != 0:
        am = tl.where(m < M, m, 0)
    if N % BN != 0:
        wn = tl.where(n < N, n, 0)
    if M * K > 2147483647:
        am = am.to(tl.int64)
    if N * K > 2147483647:
        wn = wn.to(tl.int64)
    ap = A + am[:, None] * K + k[None, :]
    wp = W + wn[:, None] * K + k[None, :]
    acc = tl.full((BM, BN), 0, tl.int32)
    for i in range(tl.cdiv(K, BK)):
        if K % BK == 0:
            a = tl.load(ap)
            w = tl.load(wp)
        else:
            keep = k[None, :] < K - i * BK
            a = tl.load(ap, keep, other=0)
            w = tl.load(wp, keep, other=0)
        acc = tl.dot(a, tl.trans(w), acc, out_dtype=tl.int32)
        ap += BK
        wp += BK

    sx = tl.load(SA + am).to(tl.float32)
    sw = tl.load(SW + wn * SW_STRIDE).to(tl.float32)
    z = acc.to(tl.float32)
    if BF:
        # int32 * BF16 rounds to BF16 twice in eager PyTorch.
        z = z.to(tl.bfloat16).to(tl.float32)
    z = z * sx[:, None]
    if BF:
        z = z.to(tl.bfloat16).to(tl.float32)
    y = (z * sw[None, :]).to(Y.dtype.element_ty)
    if HAS_BIAS:
        bias = tl.load(BIAS + wn * BIAS_STRIDE).to(tl.float32)
        y = (y.to(tl.float32) + bias[None, :]).to(Y.dtype.element_ty)
    om = m
    if M * N > 2147483647:
        om = m.to(tl.int64)
    tl.store(Y + om[:, None] * N + n[None, :], y, (m[:, None] < M) & (n[None, :] < N))


def _check_x(x):
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16) or x.ndim < 1:
        raise ValueError("x must be a CUDA FP16/BF16 tensor with a feature dimension")


def quant_rows(x):
    """Quantize each row of x. Returns int8 [M, K] and scales [M, 1]."""
    _check_x(x)
    k = x.shape[-1]
    m = math.prod(x.shape[:-1])
    x2 = x.reshape(m, k)
    bf = x.dtype == torch.bfloat16
    q = torch.empty((m, k), device=x.device, dtype=torch.int8)
    s = torch.empty((m, 1), device=x.device, dtype=x.dtype if bf else torch.float32)
    if not m:
        return q, s
    if not k:
        s.fill_(1.0013580322265625e-5)  # 1e-5 in half precision
        return q, s
    block = min(triton.next_power_of_2(k), 16384)
    with torch.cuda.device(x.device):
        _quant_rows[(m,)](x2, q, s, k, *x2.stride(), block, bf,
                          num_warps=8 if block >= 4096 else 4, num_stages=1)
    return q, s


def project(x, wq, sw, bias=None):
    """Linear layer with int8 weights wq [N, K] and per-channel scales sw [N]."""
    _check_x(x)
    if (wq.device != x.device or wq.dtype != torch.int8 or wq.ndim != 2
            or not wq.is_contiguous() or wq.shape[1] != x.shape[-1]):
        raise ValueError("wq must be contiguous CUDA int8 [N,K] on x.device")
    n, k = wq.shape
    if (sw.device != x.device or sw.numel() != n
            or sw.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        raise ValueError("sw must contain N floating-point scales on x.device")
    if bias is not None and (bias.device != x.device or bias.shape != (n,)
                             or bias.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        raise ValueError("bias must be floating [N] on x.device")
    out_shape = (*x.shape[:-1], n)
    m = math.prod(x.shape[:-1])
    out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    if not m or not n:
        return out
    if not k:
        return out.zero_() if bias is None else out.copy_(bias)
    # Largest K whose INT32 accumulator cannot overflow.
    if k > 2147483647 // (127 * 128):
        raise ValueError("feature dimension exceeds worst-case signed INT32 accumulation range")
    aq, sx = quant_rows(x)
    sw = sw.reshape(n)
    if m <= 16:
        bm, bn, bk, warps, stages = 16, 64, 64, 4, 3
    elif m <= 32:
        bm, bn, bk, warps, stages = 32, 64, 64, 4, 3
    elif m <= 64 or n <= 64:
        bm, bn, bk, warps, stages = 64, 64 if n <= 64 else 128, 64, 4, 3
    else:
        bm, bn, bk, warps, stages = 128, 128, 64, 8, 3
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    with torch.cuda.device(x.device):
        _w8a8[grid](aq, wq, sx, sw, sw if bias is None else bias, out,
                    m, n, k, sw.stride(0), 0 if bias is None else bias.stride(0),
                    x.dtype == torch.bfloat16, bias is not None, bm, bn, bk, 8,
                    num_warps=warps, num_stages=stages, enable_fp_fusion=False)
    return out
