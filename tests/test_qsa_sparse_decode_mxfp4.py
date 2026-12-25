import math

import pytest
import sgl_kernel
import torch

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available()
    or not hasattr(torch.ops.sgl_kernel, "qsa_sparse_decode_mxfp4"),
    reason="Requires an XPU build with qsa_sparse_decode_mxfp4 enabled",
)

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)


def dequant(codes, scales):
    """[N, H, 128] uint8 + [N, H, 8] UE8M0 -> [N, H, 256] fp64 (low nibble = even dim)."""
    codes = codes.cpu().long()
    nibbles = torch.stack((codes & 0xF, codes >> 4), dim=-1).flatten(-2)
    values = E2M1[nibbles & 7] * torch.where(nibbles >= 8, -1.0, 1.0)
    scale = torch.exp2(scales.cpu().view(torch.uint8).double() - 127)
    return values * scale.repeat_interleave(32, dim=-1)


def reference(q, k, v, req_to_token, row_req, indices, seq_lens, scale):
    """Row r attends the positions indices[r] in [0, seq_lens[r]) of request row_req[r]."""
    k, v = dequant(*k), dequant(*v)
    q = q.cpu().double()
    req_to_token, indices = req_to_token.cpu().long(), indices.cpu().long()
    out = torch.zeros_like(q)
    group = q.shape[1] // k.shape[1]
    for row in range(q.shape[0]):
        pos = indices[row]
        pos = pos[(pos >= 0) & (pos < int(seq_lens[row]))]
        if pos.numel() == 0:
            continue
        cols = req_to_token[int(row_req[row]), pos]
        keys = k[cols].repeat_interleave(group, dim=1)
        values = v[cols].repeat_interleave(group, dim=1)
        scores = torch.einsum("hd,khd->hk", q[row], keys) * scale
        out[row] = torch.einsum("hk,khd->hd", scores.softmax(-1), values)
    return out


def rel_errors(actual, expected, kv_heads):
    """Norm ratio per (row, GQA group), skipping rows with no visible slots."""
    actual, errors = actual.cpu().double(), []
    for row in range(expected.shape[0]):
        for g in range(kv_heads):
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


def make_inputs(rows, rows_per_request, kv_heads, context, topk, slots_total):
    requests = -(-rows // rows_per_request)
    # request 0 is unused, as SGLang's padding request
    req_to_token = torch.stack(
        [torch.randperm(slots_total)[:context] for _ in range(requests + 1)]
    ).int()
    row_req = torch.arange(rows) // rows_per_request + 1
    # verify rows: the draft tokens of a request see a growing prefix
    seq_lens = torch.tensor(
        [context - (rows_per_request - 1 - r % rows_per_request) for r in range(rows)],
        dtype=torch.int32,
    )
    indices = torch.stack(
        [torch.randperm(context)[:topk] for _ in range(rows)]
    ).int()  # some past the row's length
    indices[:, -(topk // 8) :] = -1  # trailing padding
    indices[0, 16:48] = -1  # whole padded blocks inside a selection
    q = torch.randn(rows, 8 * kv_heads + 8, 256, dtype=torch.bfloat16)[:, 8:]
    return [t.to("xpu") for t in (q, req_to_token, row_req, indices, seq_lens)]


def run(q, k, v, req_to_token, row_req, indices, seq_lens, scale, splits):
    return sgl_kernel.qsa_sparse_decode_mxfp4(
        q,
        k[0],
        v[0],
        k[1],
        v[1],
        req_to_token,
        row_req,
        indices,
        seq_lens,
        scale,
        splits,
    )


@pytest.mark.parametrize("kv_heads", [1, 2])
@pytest.mark.parametrize(
    "rows, rows_per_request, topk, splits",
    [
        (1, 1, 2051, 64),  # decode, the Qwen4 QSA top-k
        (16, 1, 300, 7),  # decode batch, splits not dividing the blocks
        (8, 8, 2051, 128),  # speculative verify, a split per block
        (24, 8, 64, 1),  # three verify requests, one split
    ],
)
def test_matches_fp64_reference(kv_heads, rows, rows_per_request, topk, splits):
    torch.manual_seed(0)
    context = 4096
    slots_total = context + 64
    q, req_to_token, row_req, indices, seq_lens = make_inputs(
        rows, rows_per_request, kv_heads, context, topk, slots_total
    )
    # scale ranges as in the Qwen4 MXFP4 KV pool (K 125..129, V 122..131), widened
    k = make_cache(slots_total, kv_heads, (124, 130))
    v = make_cache(slots_total, kv_heads, (118, 134))
    scale = 1.0 / math.sqrt(256)

    actual = run(q, k, v, req_to_token, row_req, indices, seq_lens, scale, splits)
    expected = reference(q, k, v, req_to_token, row_req, indices, seq_lens, scale)
    errors = rel_errors(actual, expected, kv_heads)

    assert actual.dtype == torch.bfloat16 and actual.shape == q.shape
    assert torch.isfinite(actual.float()).all()
    assert errors.mean() <= 2e-3 and errors.max() <= 4e-3, (errors.mean(), errors.max())


def test_splits_agree():
    """The chunk merge is exact up to fp32 rounding: any split count gives the same rows."""
    torch.manual_seed(2)
    q, req_to_token, row_req, indices, seq_lens = make_inputs(8, 8, 2, 2048, 2051, 2112)
    k, v = make_cache(2112, 2, (124, 130)), make_cache(2112, 2, (118, 134))
    outs = [
        run(q, k, v, req_to_token, row_req, indices, seq_lens, 0.0625, s).float()
        for s in (1, 5, 64, 1000)
    ]
    for out in outs[1:]:
        torch.testing.assert_close(out, outs[0], rtol=1e-2, atol=1e-2)


def test_rows_without_visible_positions_are_zero():
    torch.manual_seed(3)
    q, req_to_token, row_req, indices, seq_lens = make_inputs(4, 1, 1, 256, 64, 320)
    k, v = make_cache(320, 1, (120, 130)), make_cache(320, 1, (120, 130))
    indices[1] = -1  # all padding
    seq_lens[2] = 0  # nothing visible
    actual = run(q, k, v, req_to_token, row_req, indices, seq_lens, 0.0625, 8).cpu()

    assert (actual[1:3] == 0).all()
    assert (actual[[0, 3]].abs().amax(dim=(1, 2)) > 0).all()


def test_accepts_e8m0_scales_int32_rows_and_empty_input():
    torch.manual_seed(4)
    q, req_to_token, row_req, indices, seq_lens = make_inputs(4, 2, 1, 256, 64, 320)
    k, v = make_cache(320, 1, (120, 130)), make_cache(320, 1, (120, 130))
    expected = run(q, k, v, req_to_token, row_req, indices, seq_lens, 0.0625, 4)
    torch.testing.assert_close(
        run(q, k, v, req_to_token, row_req.int(), indices, seq_lens, 0.0625, 4),
        expected,
        rtol=0,
        atol=0,
    )
    if hasattr(torch, "float8_e8m0fnu"):
        k8 = (k[0], k[1].view(torch.float8_e8m0fnu))
        v8 = (v[0], v[1].view(torch.float8_e8m0fnu))
        torch.testing.assert_close(
            run(q, k8, v8, req_to_token, row_req, indices, seq_lens, 0.0625, 4),
            expected,
            rtol=0,
            atol=0,
        )
    empty = run(q[:0], k, v, req_to_token, row_req, indices, seq_lens, 0.0625, 4)
    assert empty.shape == (0, 8, 256)


def test_rejects_invalid_contract():
    q, req_to_token, row_req, indices, seq_lens = make_inputs(2, 1, 1, 64, 16, 80)
    k, v = make_cache(80, 1, (120, 130)), make_cache(80, 1, (120, 130))
    op = sgl_kernel.qsa_sparse_decode_mxfp4

    with pytest.raises(RuntimeError, match="8 query heads per KV head"):
        op(
            q[:, :4],
            k[0],
            v[0],
            k[1],
            v[1],
            req_to_token,
            row_req,
            indices,
            seq_lens,
            0.1,
            4,
        )
    with pytest.raises(RuntimeError, match="bf16"):
        op(
            q.half(),
            k[0],
            v[0],
            k[1],
            v[1],
            req_to_token,
            row_req,
            indices,
            seq_lens,
            0.1,
            4,
        )
    with pytest.raises(RuntimeError):
        op(
            q,
            k[0],
            v[0],
            k[1],
            v[1],
            req_to_token,
            row_req,
            indices.long(),
            seq_lens,
            0.1,
            4,
        )
    with pytest.raises(RuntimeError):
        op(q, k[0], v[0], k[1], v[1], req_to_token, row_req, indices, seq_lens, 0.1, 0)
