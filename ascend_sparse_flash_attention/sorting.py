import torch
import triton as tr
import triton.language as tl


@tr.jit
def _precedes(a, ia, b, ib, DESC: tl.constexpr):
    if a.dtype.is_floating():
        an = a != a
        bn = b != b
    else:
        an = tl.full(a.shape, False, tl.int1)
        bn = tl.full(b.shape, False, tl.int1)
    if DESC:
        before = (an & ~bn) | (~an & ~bn & (a > b))
    else:
        before = (~an & bn) | (~an & ~bn & (a < b))
    same = (an & bn) | (a == b)
    before = before | (same & (ia < ib))
    return (ia < 2147483647) & ((ib == 2147483647) | before)


@tr.jit
def _rank_tiles(X, V, I, COLS: tl.constexpr, DESC: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    part = tl.program_id(1)
    col = part * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(X + row.to(tl.int64) * COLS + col, col < COLS, 0)
    index = tl.where(col < COLS, col, 2147483647)
    before = _precedes(
        value[None, :], index[None, :], value[:, None], index[:, None], DESC
    )
    rank = tl.sum(before.to(tl.int32), 1)
    target = row.to(tl.int64) * COLS + part * BLOCK + rank
    tl.store(V + target, value, col < COLS)
    tl.store(I + target, index, col < COLS)


@tr.jit
def _merge(
    V,
    I,
    OV,
    OI,
    COLS: tl.constexpr,
    WIDTH: tl.constexpr,
    DESC: tl.constexpr,
    BLOCK: tl.constexpr,
    LOG: tl.constexpr,
):
    row, part = tl.program_id(0), tl.program_id(1)
    col = part * BLOCK + tl.arange(0, BLOCK)
    offset = row.to(tl.int64) * COLS
    v = tl.load(V + offset + col, col < COLS, 0)
    idx = tl.load(I + offset + col, col < COLS, 2147483647)
    first = (col // (2 * WIDTH)) * (2 * WIDTH)
    right = (col - first) >= WIDTH
    other = first + tl.where(right, 0, WIDTH)
    count = tl.maximum(0, tl.minimum(WIDTH, COLS - other))
    lo = tl.full((BLOCK,), 0, tl.int32)
    hi = count
    for iteration in range(LOG + 1):
        mid = (lo + hi) // 2
        active = (lo < hi) & (col < COLS)
        mv = tl.load(V + offset + other + mid, active, 0)
        mi = tl.load(I + offset + other + mid, active, 2147483647)
        better = _precedes(mv, mi, v, idx, DESC)
        lo = tl.where(active & better, mid + 1, lo)
        hi = tl.where(active & ~better, mid, hi)
    target = first + (col - first) % WIDTH + lo
    tl.store(OV + offset + target, v, col < COLS)
    tl.store(OI + offset + target, idx, col < COLS)


def sort(x, dim=-1, descending=False, stable=True):
    axis = dim % x.ndim
    data = x.movedim(axis, -1).contiguous()
    cols = data.shape[-1]
    values = torch.empty_like(data)
    indices = torch.empty(data.shape, dtype=torch.int64, device=x.device)
    if data.numel():
        rows = data.numel() // cols
        block = min(32, tr.next_power_of_2(cols))
        _rank_tiles[(rows, tr.cdiv(cols, block))](
            data, values, indices, cols, descending, block
        )
        width = block
        if width < cols:
            tmpv = torch.empty_like(values)
            tmpi = torch.empty_like(indices)
            while width < cols:
                _merge[(rows, tr.cdiv(cols, 256))](
                    values,
                    indices,
                    tmpv,
                    tmpi,
                    cols,
                    width,
                    descending,
                    256,
                    width.bit_length() - 1,
                )
                values, tmpv = tmpv, values
                indices, tmpi = tmpi, indices
                width *= 2
    return values.movedim(-1, axis).contiguous(), indices.movedim(-1, axis).contiguous()
