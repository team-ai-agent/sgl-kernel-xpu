import math

import pytest
import sgl_kernel
import torch

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available()
    or not hasattr(torch.ops.sgl_kernel, "qsa_sparse_prefill_mxfp4"),
    reason="Requires an XPU build with qsa_sparse_prefill_mxfp4 enabled",
)

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)


def dequant(codes, scales):
    """[N, H, 128] uint8 + [N, H, 8] UE8M0 -> [N, H, 256] fp64 (low nibble = even dim)."""
    codes = codes.cpu().long()
    nibbles = torch.stack((codes & 0xF, codes >> 4), dim=-1).flatten(-2)
    values = E2M1[nibbles & 7] * torch.where(nibbles >= 8, -1.0, 1.0)
    scale = torch.exp2(scales.cpu().view(torch.uint8).double() - 127)
    return values * scale.repeat_interleave(32, dim=-1)


def reference(q, k, v, slots, cu_q, kv_lens, scale):
    """Causal QSA chunk prefill: row r sees min(topk, roundup(visible, 16)) slot columns."""
    k, v = dequant(*k), dequant(*v)
    q, slots = q.cpu().double(), slots.cpu().long()
    out = torch.zeros_like(q)
    group = q.shape[1] // k.shape[1]
    topk = slots.shape[1]
    for entry in range(cu_q.numel() - 1):
        start, end = int(cu_q[entry]), int(cu_q[entry + 1])
        for row in range(start, end):
            visible = row - start + int(kv_lens[entry]) - (end - start) + 1
            limit = min(topk, (min(topk, visible) + 15) // 16 * 16)
            cols = slots[row, : max(limit, 0)]
            cols = cols[cols >= 0]
            if cols.numel() == 0:
                continue
            keys = k[cols].repeat_interleave(group, dim=1)
            values = v[cols].repeat_interleave(group, dim=1)
            scores = torch.einsum("hd,khd->hk", q[row], keys) * scale
            out[row] = torch.einsum("hk,khd->hd", scores.softmax(-1), values)
    return out


def rel_errors(actual, expected, kv_heads):
    """Norm ratio per (row, GQA group), skipping rows with no visible slots."""
    actual, errors = actual.cpu().double(), []
    for row in range(expected.shape[0]):
        for g in torch.arange(kv_heads):
            ref = expected[row, 8 * g : 8 * g + 8]
            if ref.norm() > 0:
                errors.append(
                    ((actual[row, 8 * g : 8 * g + 8] - ref).norm() / ref.norm()).item()
                )
    return torch.tensor(errors)


def make_cache(slots_total, kv_heads, scale_range, device="xpu"):
    codes = torch.randint(0, 256, (slots_total, kv_heads, 128), dtype=torch.uint8)
    lo, hi = scale_range
    scales = torch.randint(lo, hi + 1, (slots_total, kv_heads, 8), dtype=torch.uint8)
    return codes.to(device), scales.to(device)


def make_slots(cu_q, kv_lens, topk, slots_total, invalid_fraction):
    """Distinct slots per row, -1 past each row's causal window and at random holes."""
    rows = int(cu_q[-1])
    slots = torch.full((rows, topk), -1, dtype=torch.int32)
    for entry in range(cu_q.numel() - 1):
        start, end = int(cu_q[entry]), int(cu_q[entry + 1])
        for row in range(start, end):
            visible = row - start + int(kv_lens[entry]) - (end - start) + 1
            count = max(0, min(topk, visible))
            slots[row, :count] = torch.randperm(slots_total)[:count].int()
    holes = torch.rand(slots.shape) < invalid_fraction
    slots[holes] = -1
    return slots


def run(q, k, v, slots, cu_q, kv_lens, scale):
    max_q = int((cu_q[1:] - cu_q[:-1]).max())
    return sgl_kernel.qsa_sparse_prefill_mxfp4(
        q,
        k[0],
        v[0],
        k[1],
        v[1],
        slots.to("xpu"),
        cu_q.to("xpu"),
        kv_lens.to("xpu"),
        scale,
        max_q,
    )


@pytest.mark.parametrize("kv_heads", [1, 2])
@pytest.mark.parametrize(
    "q_lens, kv_lens, topk",
    [
        ([37], [37], 64),  # causal window grows past topk
        ([5, 20, 1], [70, 20, 3], 51),  # several entries, topk not a multiple of 16
        ([48], [300], 2051),  # the Qwen4 QSA top-k
    ],
)
def test_matches_fp64_reference(kv_heads, q_lens, kv_lens, topk):
    torch.manual_seed(0)
    cu_q = torch.tensor([0] + q_lens).cumsum(0)
    kv_lens = torch.tensor(kv_lens, dtype=torch.int32)
    slots_total = max(int(kv_lens.max()), topk) + 16
    # strided q: a view into a wider [T, H + 8, 256] buffer
    q = torch.randn(
        int(cu_q[-1]), 8 * kv_heads + 8, 256, device="xpu", dtype=torch.bfloat16
    )
    q = q[:, 8:]
    # scale ranges as in the Qwen4 MXFP4 KV pool (K 125..129, V 122..131), widened
    k = make_cache(slots_total, kv_heads, (124, 130))
    v = make_cache(slots_total, kv_heads, (118, 134))
    slots = make_slots(cu_q, kv_lens, topk, slots_total, invalid_fraction=0.1)
    scale = 1.0 / math.sqrt(256)

    actual = run(q, k, v, slots, cu_q, kv_lens, scale)
    errors = rel_errors(
        actual, reference(q, k, v, slots, cu_q, kv_lens, scale), kv_heads
    )

    assert actual.dtype == torch.bfloat16 and actual.shape == q.shape
    assert torch.isfinite(actual.float()).all()
    assert errors.mean() <= 2e-3 and errors.max() <= 4e-3, (errors.mean(), errors.max())


@pytest.mark.parametrize("v_scales", [(118, 125), (135, 142), (96, 117)])
def test_v_scale_range(v_scales):
    """V is exact for UE8M0 scales 118..142; below, it keeps only its multiples of 2^-10."""
    torch.manual_seed(1)
    cu_q = torch.tensor([0, 24])
    kv_lens = torch.tensor([24], dtype=torch.int32)
    q = torch.randn(24, 8, 256, device="xpu", dtype=torch.bfloat16)
    k = make_cache(64, 1, (124, 130))
    v = make_cache(64, 1, v_scales)
    slots = make_slots(cu_q, kv_lens, 32, 64, invalid_fraction=0.0)

    actual = run(q, k, v, slots, cu_q, kv_lens, 0.0625)
    expected = reference(q, k, v, slots, cu_q, kv_lens, 0.0625)

    assert torch.isfinite(actual.float()).all()
    if v_scales[0] >= 118:
        assert rel_errors(actual, expected, 1).max() <= 4e-3
    else:
        assert (actual.cpu().double() - expected).abs().max() <= 2**-10


def test_rows_without_visible_slots_are_zero():
    cu_q = torch.tensor([0, 6, 10])
    kv_lens = torch.tensor([3, 4], dtype=torch.int32)  # the first 3 rows see nothing
    q = torch.randn(10, 8, 256, device="xpu", dtype=torch.bfloat16)
    k, v = make_cache(32, 1, (120, 130)), make_cache(32, 1, (120, 130))
    slots = make_slots(cu_q, kv_lens, 16, 32, invalid_fraction=0.0)
    slots[8] = -1  # a visible row whose selected slots are all invalid

    actual = run(q, k, v, slots, cu_q, kv_lens, 0.0625).cpu()

    assert (actual[:3] == 0).all() and (actual[8] == 0).all()
    assert (actual[3:8].abs().amax(dim=(1, 2)) > 0).all()


def test_accepts_e8m0_scales_and_empty_input():
    q = torch.randn(4, 8, 256, device="xpu", dtype=torch.bfloat16)
    k, v = make_cache(16, 1, (120, 130)), make_cache(16, 1, (120, 130))
    cu_q = torch.tensor([0, 4])
    kv_lens = torch.tensor([4], dtype=torch.int32)
    slots = make_slots(cu_q, kv_lens, 16, 16, invalid_fraction=0.0)
    expected = run(q, k, v, slots, cu_q, kv_lens, 0.0625)
    if hasattr(torch, "float8_e8m0fnu"):
        k8 = (k[0], k[1].view(torch.float8_e8m0fnu))
        v8 = (v[0], v[1].view(torch.float8_e8m0fnu))
        torch.testing.assert_close(
            run(q, k8, v8, slots, cu_q, kv_lens, 0.0625), expected, rtol=0, atol=0
        )

    empty = run(q[:0], k, v, slots[:0], torch.tensor([0, 0]), kv_lens, 0.0625)
    assert empty.shape == (0, 8, 256)


def test_rejects_invalid_contract():
    q = torch.randn(2, 8, 256, device="xpu", dtype=torch.bfloat16)
    k, v = make_cache(16, 1, (120, 130)), make_cache(16, 1, (120, 130))
    slots = torch.zeros(2, 16, device="xpu", dtype=torch.int32)
    cu_q = torch.tensor([0, 2], device="xpu")
    kv_lens = torch.tensor([2], device="xpu", dtype=torch.int32)
    op = sgl_kernel.qsa_sparse_prefill_mxfp4

    with pytest.raises(RuntimeError, match="8 query heads per KV head"):
        op(q[:, :4], k[0], v[0], k[1], v[1], slots, cu_q, kv_lens, 0.1, 2)
    with pytest.raises(RuntimeError, match="bf16"):
        op(q.half(), k[0], v[0], k[1], v[1], slots, cu_q, kv_lens, 0.1, 2)
    with pytest.raises(RuntimeError):
        op(q, k[0], v[0], k[1], v[1], slots.long(), cu_q, kv_lens, 0.1, 2)
    with pytest.raises(RuntimeError):
        op(q, k[0], v[0], k[1], v[1], slots, cu_q.cpu(), kv_lens, 0.1, 2)
