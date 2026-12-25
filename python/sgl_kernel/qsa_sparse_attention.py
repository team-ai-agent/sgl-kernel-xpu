"""Python entry point for QSA sparse attention on XPU."""

from typing import Optional

import torch


def qsa_sparse_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    token_slots: torch.Tensor,
    softmax_scale: Optional[float] = None,
) -> torch.Tensor:
    """Apply sparse attention over physical K/V cache slots."""
    return torch.ops.sgl_kernel.qsa_sparse_attention(
        q, k_cache, v_cache, token_slots, softmax_scale
    )


def qsa_sparse_prefill_mxfp4(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    slots: torch.Tensor,
    cu_q: torch.Tensor,
    kv_lens: torch.Tensor,
    softmax_scale: float,
    max_q: int,
) -> torch.Tensor:
    """Sparse chunk prefill over an MXFP4 KV pool (Xe2): every query row attends to
    the pool slots in its row of ``slots`` (-1: none) that are causally visible.

    ``k_cache``/``v_cache`` are E2M1 code bytes ``[slots, kv_heads, 128]``,
    ``k_scales``/``v_scales`` their UE8M0 exponents ``[slots, kv_heads, 8]``; ``cu_q``
    and ``kv_lens`` give each entry's query rows and context length."""
    return torch.ops.sgl_kernel.qsa_sparse_prefill_mxfp4(
        q,
        k_cache,
        v_cache,
        k_scales.view(torch.uint8),
        v_scales.view(torch.uint8),
        slots,
        cu_q,
        kv_lens,
        softmax_scale,
        max_q,
    )


def qsa_sparse_decode_mxfp4(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    req_to_token: torch.Tensor,
    row_req: torch.Tensor,
    indices: torch.Tensor,
    seq_lens: torch.Tensor,
    softmax_scale: float,
    num_splits: int,
) -> torch.Tensor:
    """Sparse decode / speculative verify over an MXFP4 KV pool (Xe2): row ``r``
    attends the logical positions ``indices[r]`` of request ``row_req[r]`` that are
    ``>= 0`` and below ``seq_lens[r]`` (pool slots from ``req_to_token``), with the
    selection split into up to ``num_splits`` chunks merged by log-sum-exp.

    The pool layout is that of ``qsa_sparse_prefill_mxfp4``."""
    return torch.ops.sgl_kernel.qsa_sparse_decode_mxfp4(
        q,
        k_cache,
        v_cache,
        k_scales.view(torch.uint8),
        v_scales.view(torch.uint8),
        req_to_token,
        row_req,
        indices,
        seq_lens,
        softmax_scale,
        num_splits,
    )


def qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Compute the attention scores for prefill with MQA."""
    return torch.ops.sgl_kernel.qsa_mqa_prefill(q, k, starts, ends, scale)


def qsa_mqa_decode(
    q: torch.Tensor,
    cache: torch.Tensor,
    pages: torch.Tensor,
    lengths: torch.Tensor,
    columns: int,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Compute the attention scores for decode with MQA."""
    return torch.ops.sgl_kernel.qsa_mqa_decode(q, cache, pages, lengths, columns, scale)
