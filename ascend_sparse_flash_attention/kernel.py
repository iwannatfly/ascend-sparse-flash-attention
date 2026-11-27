"""Sparse attention with device index deduplication and fused online softmax."""

import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cann import extension as ascend


@tr.jit
def _indices(
    SI,
    SO,
    HK: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    TOP: tl.constexpr,
    IB: tl.constexpr,
    IH: tl.constexpr,
    IS: tl.constexpr,
    IK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    query = row % SQ
    head = (row // SQ) % HK
    batch = row // (SQ * HK)
    i = tl.arange(0, BLOCK)
    source = tl.where(
        i < TOP, batch.to(tl.int64) * IB + head * IH + query * IS + i * IK, 0
    )
    index = tl.load(SI + source, i < TOP, SK)
    index = tl.where((index >= 0) & (index < SK), index, SK).to(tl.float32)
    ordered = ascend.sort(index, descending=False).to(tl.int32)
    tl.store(SO + tl.where(i < TOP, row.to(tl.int64) * TOP + i, 0), ordered, i < TOP)


@tr.jit
def _sparse(
    Q,
    K,
    V,
    SI,
    O,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    TOP: tl.constexpr,
    QB: tl.constexpr,
    QH: tl.constexpr,
    QS: tl.constexpr,
    QD: tl.constexpr,
    KB: tl.constexpr,
    KH: tl.constexpr,
    KS: tl.constexpr,
    KD: tl.constexpr,
    VB: tl.constexpr,
    VH: tl.constexpr,
    VS: tl.constexpr,
    VD: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
    TK: tl.constexpr,
    TV: tl.constexpr,
):
    value_tiles: tl.constexpr = tr.cdiv(DV, TV)
    headblock = tl.program_id(0) // value_tiles
    valueblock = tl.program_id(0) % value_tiles
    query, bh = tl.program_id(1), tl.program_id(2)
    group: tl.constexpr = HQ // HK
    batch = bh // HK
    kvhead = bh % HK
    localhead = headblock * TM + tl.arange(0, TM)
    heads = kvhead * group + localhead
    ki = tl.arange(0, TN)
    di = tl.arange(0, TK)
    vi = valueblock * TV + tl.arange(0, TV)
    maximum = tl.full((TM,), -float("inf"), tl.float32)
    total = tl.full((TM,), 0, tl.float32)
    bad = tl.full((TM,), 0, tl.int32)
    output = tl.full((TM, TV), 0, tl.float32)
    for block in range(tr.cdiv(TOP, TN)):
        j = block * TN + ki
        offset = (bh.to(tl.int64) * SQ + query) * TOP + j
        index = tl.load(SI + tl.where(j < TOP, offset, 0), j < TOP, SK)
        previous = tl.load(
            SI + tl.where((j > 0) & (j < TOP), offset - 1, 0), (j > 0) & (j < TOP), -1
        )
        valid = (
            (j < TOP) & (index >= 0) & (index < SK) & ((j == 0) | (index != previous))
        )
        if CAUSAL:
            valid = valid & (index <= query + SK - SQ)
        scores = tl.full((TM, TN), 0, tl.float32)
        for part in range(tr.cdiv(D, TK)):
            width = part * TK + di
            qvalid = (localhead[:, None] < group) & (width[None, :] < D)
            qoffset = tl.where(
                qvalid,
                batch.to(tl.int64) * QB
                + heads[:, None] * QH
                + query * QS
                + width[None, :] * QD,
                0,
            )
            q = tl.load(Q + qoffset, qvalid, 0).to(tl.float32)
            kvalid = valid[None, :] & (width[:, None] < D)
            koffset = tl.where(
                kvalid,
                batch.to(tl.int64) * KB
                + kvhead * KH
                + index[None, :].to(tl.int64) * KS
                + width[:, None] * KD,
                0,
            )
            k = tl.load(K + koffset, kvalid, 0).to(tl.float32)
            scores = tl.dot(q, k, scores, input_precision="ieee")
        scores = tl.where(
            valid[None, :] & (localhead[:, None] < group), scores * SCALE, -float("inf")
        )
        bad = bad + tl.sum(
            ((scores != scores) | (scores == float("inf"))).to(tl.int32), 1
        )
        next_max = tl.maximum(maximum, tl.max(scores, 1))
        alpha = tl.where(maximum == -float("inf"), 0, tl.exp(maximum - next_max))
        probability = tl.where(
            scores == -float("inf"), 0, tl.exp(scores - next_max[:, None])
        )
        total = total * alpha + tl.sum(probability, 1)
        vvalid = valid[:, None] & (vi[None, :] < DV)
        voffset = tl.where(
            vvalid,
            batch.to(tl.int64) * VB
            + kvhead * VH
            + index[:, None].to(tl.int64) * VS
            + vi[None, :] * VD,
            0,
        )
        v = tl.load(V + voffset, vvalid, 0).to(tl.float32)
        output = tl.dot(probability, v, output * alpha[:, None], input_precision="ieee")
        maximum = next_max
    result = tl.where(total[:, None] > 0, output / total[:, None], 0)
    result = tl.where(bad[:, None] > 0, float("nan"), result)
    output_valid = (localhead[:, None] < group) & (vi[None, :] < DV)
    output_offset = tl.where(
        output_valid,
        ((batch.to(tl.int64) * HQ + heads[:, None]) * SQ + query) * DV + vi[None, :],
        0,
    )
    tl.store(O + output_offset, result, output_valid)


def attention(query, key, value, indices, scale, causal):
    b, heads, sequence, width = query.shape
    kb, kvheads, key_length, kwidth = key.shape
    if (
        b != kb
        or width != kwidth
        or not kvheads
        or heads % kvheads
        or value.shape[:3] != key.shape[:3]
    ):
        raise ValueError("Sparse attention batch/head/sequence dimensions disagree")
    if indices.shape[:3] != (b, kvheads, sequence):
        raise ValueError("Sparse index dimensions disagree")
    top = indices.shape[-1]
    out = torch.empty(
        (b, heads, sequence, value.shape[-1]), dtype=query.dtype, device=query.device
    )
    if not out.numel():
        return out
    if not top:
        return out.zero_()
    if key_length <= 2**24 and top <= 4096:
        sorted_indices = torch.empty(
            indices.shape, dtype=torch.int32, device=indices.device
        )
        _indices[(b * kvheads * sequence,)](
            indices,
            sorted_indices,
            kvheads,
            sequence,
            key_length,
            top,
            *indices.stride(),
            max(1, tr.next_power_of_2(top)),
        )
    else:
        from .sorting import sort

        sorted_indices = sort(indices.contiguous(), -1)[0].contiguous()
    # Keep index buffers alive until producer and consumer kernels complete.
    torch.npu.synchronize(query.device)
    # Keep value tiles within the 910B vector-local memory budget, including
    # the conversion buffers needed by FP16/BF16 output stores.
    value_tile = max(16, min(128, tr.next_power_of_2(value.shape[-1])))
    _sparse[
        (
            tr.cdiv(heads // kvheads, 16) * tr.cdiv(value.shape[-1], value_tile),
            sequence,
            b * kvheads,
        )
    ](
        query,
        key,
        value,
        sorted_indices,
        out,
        heads,
        kvheads,
        sequence,
        key_length,
        width,
        value.shape[-1],
        top,
        *query.stride(),
        *key.stride(),
        *value.stride(),
        float(scale),
        causal,
        16,
        32,
        32,
        value_tile,
        enable_fp_fusion=False,
    )
    torch.npu.synchronize(query.device)
    return out
