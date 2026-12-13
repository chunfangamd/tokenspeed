# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Sparse MoE stages with BF16 experts (``moe.py`` for MXFP4 experts).

The block computes what ``moe.py`` computes, with BF16 weights and
activations and the roundings of TokenSpeed's BF16 MoE path at one row
(``gluon_bf16_moe`` with FP32 atomic combine, and BF16 dense projections for
the shared expert):

* a routed expert's gate and up projections stay FP32, and its intermediate
  is ``bf16(silu(gate) * up)``;
* the shared expert's gate and up projections are rounded to BF16 first;
* each routed expert's down projection stays FP32: the routed sum
  ``sum_k w_k down_k`` is rounded to BF16 once. The shared expert's down
  projection is rounded to BF16.

Routing (M3 and :func:`moe.routing`) and the block output are as in
``moe.py``. The stages read the weights in place: the routed experts'
``w13`` (gate rows, then up rows) and ``w2``, and the shared expert's fused
``gate_up_proj`` and ``down_proj``, all row-major.

The routed experts may instead be block-scaled FP8 (E4M3 with an FP32
inverse scale per 128 x 128 block, a BF16 shared expert beside them), as
TokenSpeed's FP8 MoE path (``triton_fp8_block_precomputed_moe_apply``)
reads them: the E4M3 values widen to BF16 exactly, and each 128-wide K
block's FP32 partial product times the block's inverse scale joins the
sum, so neither weights nor activations are requantized. M5 then runs the
routed chains on the FP8 tiles and the shared expert's chains on its BF16
tiles in a second pass.

* expert up (M4), :data:`UP_BLOCKS` tasks: rank ``r`` (0-10, 10 the shared
  expert) x 16 intermediate columns; at one row, 220 tasks of two such
  blocks each, loaded together. A routed task streams one unit per row
  (the row's expert), two in flight; a shared task reads its weights once
  for every row. M4 publishes the intermediates as BF16 pairs (``dnb``).
* expert down (M5), 160 tasks of 16 hidden columns. A task's chains are the
  (row, rank) down projections, 16 per rank-3 BF16 MFMA, as in ``moe.py``.
  The epilogue is ``moe.down_epilogue``.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._extern import wave_uniform_i32
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import bf16, mx, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp import moe
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp.dims import HIDDEN

INTER = moe.INTER
TOP_K = moe.TOP_K
RANKS = moe.RANKS
COLUMNS = gl.constexpr(16)  # intermediate columns of an M4 task
BLOCKS = gl.constexpr(40)  # INTER / COLUMNS
UP_BLOCKS = gl.constexpr(440)  # RANKS * BLOCKS
# Blocks an M4 task streams at one row: two, in flight together (a row's
# one unit alone left most of a task's load latency exposed, in two rounds).
ROW_BLOCKS = gl.constexpr(2)
# The FP8 experts' scale blocks: 128 x 128 weights share one inverse scale.
SCALE_BLOCK = gl.constexpr(128)
# FP8 tiles take half a BF16 tile's registers: how far ahead an M4 task
# loads units (rows past one row) and an M5 task loads chain groups.
FP8_UNITS_AHEAD = gl.constexpr(2)
FP8_GROUPS_AHEAD = gl.constexpr(1)


def up_tasks(rows: int) -> int:
    """M4's tasks at ``rows`` rows: one per block, or past one row one per
    ``ROW_BLOCKS`` blocks of a rank."""
    return int(UP_BLOCKS) // (int(ROW_BLOCKS) if rows == 1 else 1)


ROW_PAIRS = gl.constexpr(3520)  # RANKS * INTER / 2: a row's intermediates

REGIONS = (
    ("lg", 256),  # router logits, BF16 pairs
    ("sg", 1),  # shared expert gate logit (f32)
    ("dnb", int(ROW_PAIRS)),  # each rank's intermediate, BF16 pairs
)
# A plan whose FP8 experts are packed into N16/K32 tiles (layer.py's
# "fp8n16k32" format) also has this region, which nothing reads.
N16K32_REGIONS = (("n16k32", 1),)


@gluon.constexpr_function
def _n16k32(plan):
    """Whether the plan's FP8 experts are packed into N16/K32 tiles."""
    return any(name == N16K32_REGIONS[0][0] for name, _ in plan.plan.regions)


def stages(
    bases: dict[str, int], rows: int, X: str, W: str, OUT: tuple[str, ...]
) -> tuple[Stage, ...]:
    """M3-M5 for ``rows`` rows (arguments as ``moe.stages``)."""
    m3, m4, m5 = placement(bases, ("m3", "m4", "m5"))
    return (
        Stage(
            "m3",
            int(moe.ROUTER_TASKS) * -(-rows // moe.router_rows(rows)),
            m3,
            reads=(X + "xbf",),
            writes=("lg", "sg"),
        ),
        Stage("m4", up_tasks(rows), m4, reads=("lg", X + "xbf"), writes=("dnb",)),
        Stage(
            "m5",
            int(moe.DOWN_TASKS),
            m5,
            reads=("lg", "dnb", W, X + "inj", "sg"),
            writes=OUT,
        ),
    )


@aggregate
class Weights:
    """The MoE block's weights (``weights.MoeBf16Weights``), read in place:
    BF16, or routed experts in block-scaled FP8."""

    router_w: gl.tensor  # router, BF16 [EXPERTS, HIDDEN]
    gate_w: gl.tensor  # shared expert gate, BF16 [HIDDEN]
    w13: gl.tensor  # routed gate / up, BF16 or E4M3 [EXPERTS, 2 INTER, HIDDEN]
    w2: gl.tensor  # routed down, BF16 or E4M3 [EXPERTS, HIDDEN, INTER]
    shared_gu: gl.tensor  # shared gate / up, BF16 [2 INTER, HIDDEN]
    shared_dn: gl.tensor  # shared down, BF16 [HIDDEN, INTER]
    # The FP32 inverse scales of E4M3 w13 [EXPERTS, 2 INTER / 128,
    # HIDDEN / 128] and w2 [EXPERTS, HIDDEN / 128, INTER / 128], or None for
    # BF16 experts.
    s13: gl.tensor | gl.constexpr
    s2: gl.tensor | gl.constexpr


@gluon.jit
def _up_tiles(w):
    """Issue the loads of one M4 unit: the gate rows of the task's 16
    columns (16-row block ``q`` of ``w``) and their up rows (block
    ``BLOCKS + q``). ``w`` points at block ``q`` of an expert's gate / up."""
    return bf16.load_row_major_tiles(
        w,
        nb0=0,
        K=HIDDEN,
        kit0=0,
        KITS=HIDDEN // 32,
        SPLIT=4,
        NW=2,
        GROUP=1,
        GROUP_STRIDE=BLOCKS,
    )


@gluon.jit
def _swiglu(out, ROUND: gl.constexpr):
    """``bf16(silu(gate) * up)`` of a GEMV result ``out [RP, 32]`` (gate in
    columns 0-15, up in 16-31), as FP32 ``[RP, 16]``. With ``ROUND``, gate
    and up are rounded to BF16 first."""
    RP: gl.constexpr = out.shape[0]
    if ROUND:
        out = out.to(gl.bfloat16).to(gl.float32)
    out = gl.reshape(out, [RP, 2, 16])
    lay: gl.constexpr = out.type.layout
    half = gl.arange(0, 2, gl.SliceLayout(0, gl.SliceLayout(2, lay)))[None, :, None]
    gate = gl.sum(gl.where(half == 0, out, 0.0), axis=1)
    up = gl.sum(gl.where(half == 1, out, 0.0), axis=1)
    sig = 1.0 / (1.0 + gl.exp(-gate))
    return ((gate * sig) * up).to(gl.bfloat16).to(gl.float32)


@gluon.jit
def up_stage(mb, task, weights, X: gl.constexpr):
    """M4 task ``task``: rank ``task // 40``, intermediate columns
    ``16 (task % 40) ..`` of every row, published as BF16 pairs of ``dnb``.
    At one row, a task streams ``ROW_BLOCKS`` blocks of a rank
    (:func:`_row_up_stage`).

    Args:
        weights: The block's :class:`Weights`.
        X: Region prefix of the MLP mixer (its BF16 rows ``xbf``).
    """
    mb.stamp("m4", trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    if weights.s13 is None:
        if R == 1:
            _row_up_stage(mb, task, weights, X)
        else:
            _rows_up_stage(mb, task, weights, X)
    else:
        if R == 1:
            _row_up_stage_fp8(mb, task, weights, X)
        else:
            _rows_up_stage_fp8(mb, task, weights, X)
    mb.stamp("m4", trace.COMPUTED)
    mb.stamp("m4", trace.END)


@gluon.jit
def _row_up_stage(mb, task, weights, X: gl.constexpr):
    """M4 task ``task`` of a one-row launch: blocks ``q`` and ``q + BLOCKS /
    ROW_BLOCKS ..`` of rank ``task // (BLOCKS / ROW_BLOCKS)``, their loads in
    flight together. Each block's GEMV and epilogue are those of a block
    task (:func:`_rows_up_stage`), so the bits are the same."""
    gl.static_assert(BLOCKS % ROW_BLOCKS == 0)
    PER: gl.constexpr = BLOCKS // ROW_BLOCKS
    rank = task // PER
    q = task % PER
    x_smem, _ = bf16.load_rows(mb, X + "xbf", 0, HIDDEN, 1)
    routes = moe.routing(mb)
    mb.stamp("m4", trace.READY)
    if rank < TOP_K:
        w = _expert_rows(weights, routes, rank, 0, q)
    else:
        w = weights.shared_gu + q * (COLUMNS * HIDDEN)
    loaded = ()
    for j in gl.static_range(ROW_BLOCKS):
        loaded += (_up_tiles(w + j * (PER * COLUMNS * HIDDEN)),)
    gl.amd.hint.sched_barrier()
    for j in gl.static_range(ROW_BLOCKS):
        out = bf16.gemv(x_smem, loaded[j], FIRST=0, ROWS=1)
        pair = (rank * INTER + (q + j * PER) * COLUMNS) // 2
        # The shared expert rounds gate and up to BF16 first.
        if rank < TOP_K:
            values = _swiglu(out, False)
        else:
            values = _swiglu(out, True)
        mx.put_bf16(mb, "dnb", pair, gl.reshape(values, [16]))


@gluon.jit
def _rows_up_stage(mb, task, weights, X: gl.constexpr):
    """M4 task ``task`` past one row: rank ``task // BLOCKS``, block ``task %
    BLOCKS`` (see :func:`up_stage`)."""
    R: gl.constexpr = schedule.rows(mb.plan)
    rank = task // BLOCKS
    q = task % BLOCKS
    # M2 published the rows before M3 ran: the poll returns at once, and each
    # GEMV then waits only for its own weights.
    x_smem, _ = bf16.load_rows(mb, X + "xbf", 0, HIDDEN, R)
    routes = moe.routing(mb)
    mb.stamp("m4", trace.READY)
    pair = (rank * INTER + q * COLUMNS) // 2
    if rank < TOP_K:
        # One unit per row: the row's expert. Two in flight; unit u + 2
        # issues once unit u's registers are free.
        loaded = ()
        for u in gl.static_range(min(R, 2)):
            loaded += (_up_tiles(_expert_rows(weights, routes, rank, u, q)),)
        for u in gl.static_range(R):
            out = bf16.gemv(x_smem, loaded[u], FIRST=u, ROWS=1)
            gl.amd.hint.sched_barrier()
            if u + 2 < R:
                loaded += (_up_tiles(_expert_rows(weights, routes, rank, u + 2, q)),)
            mx.put_bf16(mb.row(u), "dnb", pair, gl.reshape(_swiglu(out, False), [16]))
    else:
        tiles = _up_tiles(weights.shared_gu + q * (COLUMNS * HIDDEN))
        rows = bf16.gemv(x_smem, tiles, FIRST=0, ROWS=R)
        mx.put_bf16_rows(mb, "dnb", pair, _swiglu(rows, True))


@gluon.jit
def _row_up_stage_fp8(mb, task, weights, X: gl.constexpr):
    """:func:`_row_up_stage` with block-scaled FP8 routed experts: a routed
    task's blocks run :func:`_gemv_block_scaled`; the shared expert's run
    as in :func:`_row_up_stage`."""
    gl.static_assert(BLOCKS % ROW_BLOCKS == 0)
    PER: gl.constexpr = BLOCKS // ROW_BLOCKS
    rank = task // PER
    q = task % PER
    x_smem, _ = bf16.load_rows(mb, X + "xbf", 0, HIDDEN, 1)
    routes = moe.routing(mb)
    mb.stamp("m4", trace.READY)
    # Each branch's body is a helper: the routed and shared tiles differ in
    # type, and a variable both branches assign must not.
    if rank < TOP_K:
        _row_up_routed_fp8(mb, x_smem, weights, _expert(routes, rank, 0), rank, q, PER)
    else:
        _row_up_shared(mb, x_smem, weights.shared_gu + q * (COLUMNS * HIDDEN), rank, q, PER)


@gluon.jit
def _row_up_routed_fp8(mb, x_smem, weights, expert, rank, q, PER: gl.constexpr):
    """The ``ROW_BLOCKS`` FP8 blocks ``q, q + PER, ..`` of a one-row routed
    M4 task of ``expert``, their loads in flight together."""
    loaded = ()
    scales = ()
    for j in gl.static_range(ROW_BLOCKS):
        loaded += (_fp8_unit_tiles(mb.plan, weights.w13, expert, q + j * PER),)
        scales += (_up_scales(weights.s13, expert, q + j * PER),)
    gl.amd.hint.sched_barrier()
    for j in gl.static_range(ROW_BLOCKS):
        out = _gemv_block_scaled(x_smem, loaded[j], scales[j], FIRST=0)
        pair = (rank * INTER + (q + j * PER) * COLUMNS) // 2
        mx.put_bf16(mb, "dnb", pair, gl.reshape(_swiglu(out, False), [16]))


@gluon.jit
def _row_up_shared(mb, x_smem, w, rank, q, PER: gl.constexpr):
    """The ``ROW_BLOCKS`` BF16 blocks of a one-row shared-expert M4 task
    (``w``: block ``q``'s gate rows), as :func:`_row_up_stage` runs them."""
    loaded = ()
    for j in gl.static_range(ROW_BLOCKS):
        loaded += (_up_tiles(w + j * (PER * COLUMNS * HIDDEN)),)
    gl.amd.hint.sched_barrier()
    for j in gl.static_range(ROW_BLOCKS):
        out = bf16.gemv(x_smem, loaded[j], FIRST=0, ROWS=1)
        pair = (rank * INTER + (q + j * PER) * COLUMNS) // 2
        mx.put_bf16(mb, "dnb", pair, gl.reshape(_swiglu(out, True), [16]))


@gluon.jit
def _rows_up_stage_fp8(mb, task, weights, X: gl.constexpr):
    """:func:`_rows_up_stage` with block-scaled FP8 routed experts (see
    :func:`_row_up_stage_fp8`)."""
    R: gl.constexpr = schedule.rows(mb.plan)
    rank = task // BLOCKS
    q = task % BLOCKS
    x_smem, _ = bf16.load_rows(mb, X + "xbf", 0, HIDDEN, R)
    routes = moe.routing(mb)
    mb.stamp("m4", trace.READY)
    pair = (rank * INTER + q * COLUMNS) // 2
    if rank < TOP_K:
        AHEAD: gl.constexpr = min(R, FP8_UNITS_AHEAD)
        loaded = ()
        scales = ()
        for u in gl.static_range(AHEAD):
            expert = _expert(routes, rank, u)
            loaded += (_fp8_unit_tiles(mb.plan, weights.w13, expert, q),)
            scales += (_up_scales(weights.s13, expert, q),)
        for u in gl.static_range(R):
            out = _gemv_block_scaled(x_smem, loaded[u], scales[u], FIRST=u)
            gl.amd.hint.sched_barrier()
            if u + AHEAD < R:
                expert = _expert(routes, rank, u + AHEAD)
                loaded += (_fp8_unit_tiles(mb.plan, weights.w13, expert, q),)
                scales += (_up_scales(weights.s13, expert, q),)
            mx.put_bf16(mb.row(u), "dnb", pair, gl.reshape(_swiglu(out, False), [16]))
    else:
        tiles = _up_tiles(weights.shared_gu + q * (COLUMNS * HIDDEN))
        rows = bf16.gemv(x_smem, tiles, FIRST=0, ROWS=R)
        mx.put_bf16_rows(mb, "dnb", pair, _swiglu(rows, True))


@gluon.jit
def _fp8_unit_tiles(PLAN: gl.constexpr, w13, expert, q):
    """The FP8 tiles of block ``q`` of ``expert``, as :func:`_up_tiles`
    lays them out, from a row-major or an N16/K32-packed ``w13``."""
    if _n16k32(PLAN):
        tiles = _up_tiles_n16k32(w13 + expert.to(gl.int64) * (2 * INTER * HIDDEN), q)
    else:
        tiles = _up_tiles(_unit_rows(w13, expert, q))
    return tiles


@gluon.jit
def _up_tiles_n16k32(bank, q):
    """:func:`_up_tiles` from an expert's ``w13`` bank packed into N16/K32
    tiles (``bank``: its first byte): each wave's k-iteration of a 16-row
    block is one contiguous 512-byte tile, where lane ``g * 16 + n`` reads
    row ``n``'s values ``8 g .. 8 g + 7`` (bytes ``256 (g // 2) + 16 n + 8 (g
    % 2)``). Block ``q``'s gate rows are tile row ``q``, its up rows tile row
    ``BLOCKS + q``."""
    SPLIT: gl.constexpr = 4
    NW: gl.constexpr = 2
    KT: gl.constexpr = HIDDEN // 32
    bl: gl.constexpr = bf16.b_layout(SPLIT, NW)
    s = gl.arange(0, SPLIT, gl.SliceLayout(1, gl.SliceLayout(2, bl)))
    k = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(2, bl)))
    n = gl.arange(0, 16 * NW, gl.SliceLayout(0, gl.SliceLayout(1, bl)))
    block = q + (n // 16) * BLOCKS
    lane = ((k // 16) * 256 + k % 16)[None, :, None] + ((n % 16) * 16)[None, None, :]
    offset = (block[None, None, :] * KT + s[:, None, None]) * 512 + lane
    tiles = ()
    for i in gl.static_range(KT // SPLIT):
        tiles += (gl.amd.cdna4.buffer_load(bank, offset + i * SPLIT * 512, cache=".cg"),)
    return tiles


@gluon.jit
def _up_scales(s13, expert, q):
    """The FP32 inverse scales of the columns of :func:`_up_tiles`'s result
    for block ``q`` of ``expert``: one ``[32]`` vector (gate rows' scale in
    columns 0-15, up rows' in 16-31) per 128-wide K block of HIDDEN, in the
    column layout of :func:`_gemv_block_scaled`'s sum."""
    KB: gl.constexpr = HIDDEN // SCALE_BLOCK
    lay: gl.constexpr = bf16.mfma_layout(4, 2)
    n = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(1, lay)))
    row = gl.where(n < 16, q * COLUMNS, INTER + q * COLUMNS) // SCALE_BLOCK
    ptr = s13 + expert.to(gl.int64) * ((2 * INTER // SCALE_BLOCK) * KB) + row * KB
    scales = ()
    for k in gl.static_range(KB):
        scales += (gl.load(ptr + k),)
    return scales


@gluon.jit
def _gemv_block_scaled(x_smem, tiles, scales, FIRST: gl.constexpr):
    """:func:`bf16.gemv` of row ``FIRST`` by FP8 E4M3 tiles of
    :func:`_up_tiles`, whose chain step ``i`` covers 128-wide K block ``i``:
    each step's FP32 partial product times its columns' inverse scales
    ``scales[i]`` (:func:`_up_scales`) joins the sum, as TokenSpeed's FP8
    MoE path scales each block's partial product."""
    SPLIT: gl.constexpr = tiles[0].shape[0]
    NW: gl.constexpr = tiles[0].shape[2] // 16
    gl.static_assert(SPLIT * 32 == SCALE_BLOCK)
    lay: gl.constexpr = bf16.mfma_layout(SPLIT, NW)
    al: gl.constexpr = bf16.a_layout(SPLIT, NW)
    zero = gl.zeros([SPLIT, 16, 16 * NW], gl.float32, lay)
    acc = zero
    for i in gl.static_range(len(tiles)):
        a = bf16._a_tile(x_smem, i * SPLIT, FIRST, 1, SPLIT, al)
        part = gl.amd.cdna4.mfma(a, tiles[i].to(gl.bfloat16), zero)
        acc = acc + part * scales[i][None, None, :]
    return mx.gemv_result(acc, 1)


@gluon.jit
def _expert(routes, rank, r: gl.constexpr):
    """Row ``r``'s rank-``rank`` expert. Wave-uniform, so the loads from its
    weights take a scalar base."""
    return wave_uniform_i32(moe._pick(moe._route_row(routes, r)[0], rank))


@gluon.jit
def _unit_rows(w13, expert, q):
    """The gate rows of block ``q`` of ``expert`` in ``w13``."""
    return w13 + (expert.to(gl.int64) * (2 * INTER) + q * COLUMNS) * HIDDEN


@gluon.jit
def _expert_rows(weights, routes, rank, r: gl.constexpr, q):
    """The gate rows of block ``q`` of row ``r``'s rank-``rank`` expert."""
    return _unit_rows(weights.w13, _expert(routes, rank, r), q)


@gluon.constexpr_function
def _batch_layouts(num_warps):
    """Rank-3 BF16 MFMA over a group of 16 M5 chains, and its operands."""
    return (
        bf16.mfma_layout(num_warps, 1),
        bf16.a_layout(num_warps, 1),
        bf16.b_layout(num_warps, 1),
    )


@gluon.jit
def _down_tiles(task, group: gl.constexpr, experts, weights, R: gl.constexpr):
    """Issue the weight loads of chains ``16 group ..`` of M5 task ``task``:
    each chain's ``[16 hidden columns, INTER]`` rows, one ``[16, 32, 16]``
    B tile per k-iteration. Chains past the last row load nothing."""
    bl: gl.constexpr = _batch_layouts(gl.num_warps())[2]
    cb = group * 16 + gl.arange(0, 16, gl.SliceLayout(1, gl.SliceLayout(2, bl)))
    kb = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(2, bl)))
    nb = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(1, bl)))
    eb = moe._chain_values(experts, cb, R)
    used, _, rank = moe._chain_rows(cb, R)
    routed = used & (rank < TOP_K)
    rows = (task * 16 + nb)[None, None, :] * INTER + kb[None, :, None]
    base = gl.where(
        routed[:, None, None],
        weights.w2 + eb.to(gl.int64)[:, None, None] * (HIDDEN * INTER) + rows,
        weights.shared_dn + rows,
    )
    tiles = ()
    for i in gl.static_range(INTER // 32):
        tiles += (gl.load(base + i * 32, mask=used[:, None, None], other=0.0),)
    return tiles


@gluon.jit
def _down_inputs(mb, task, M: gl.constexpr, W: gl.constexpr):
    """Poll M5 task ``task``'s inputs for every row: ``moe.block_inputs``,
    then each chain's intermediate into LDS.

    Returns:
        ``(x_lo, x_hi, block)``: BF16 ``[S, 512]`` and ``[S, 128]`` in LDS,
        values ``0 .. 511`` and ``512 .. 639`` of each chain (chain ``c`` in
        row ``c``, ``S = moe._chain_slots(rows)``; rows past the chains hold
        0; LDS shapes are powers of 2), and ``moe.block_inputs``.
    """
    R: gl.constexpr = schedule.rows(mb.plan)
    S: gl.constexpr = moe._chain_slots(R)
    NW: gl.constexpr = gl.num_warps()
    block = moe.block_inputs(mb, task, M, W)
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    lo = gl.allocate_shared_memory(gl.int32, [S, 256], flat)
    hi = gl.allocate_shared_memory(gl.int32, [S, 64], flat)
    # A chain's 320 pairs in 5 parts of 64, a part's chains across the
    # waves. Throttle: wave 0 first waits for M4's tasks.
    wl: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [NW, 1], [1, 0])
    ok, row, rank = moe._chain_rows(gl.arange(0, S, gl.SliceLayout(1, wl)), R)
    p = gl.arange(0, 64, gl.SliceLayout(0, wl))[None, :]
    first = mb.row_offset(row)[:, None] + gl.where(ok[:, None], rank[:, None] * 320, 0)
    mb.row(R - 1).pre_poll_spread("dnb", ROW_PAIRS)
    for part in gl.static_range(0, 5, 4):
        offsets = ()
        for j in gl.static_range(part, min(part + 4, 5)):
            offsets += (mb.pairs("dnb", first + j * 64 + p),)
        got = mb.poll_pairs(offsets)
        for j in gl.static_range(len(got)):
            value = gl.where(ok[:, None], got[j], 0)
            if part + j < 4:
                lo.slice((part + j) * 64, 64, 1).store(value)
            else:
                hi.store(value)
    gl.barrier()
    return (
        lo.reinterpret(gl.bfloat16, [S, 512], flat),
        hi.reinterpret(gl.bfloat16, [S, 128], flat),
        block,
    )


@gluon.jit
def _down_chain_group(x_lo, x_hi, tiles, group: gl.constexpr):
    """The rank-batched MFMA chain of chains ``16 group ..``: each chain's
    intermediate (LDS rows of :func:`_down_inputs`, broadcast to every MFMA
    row) times its tiles."""
    mma: gl.constexpr = _batch_layouts(gl.num_warps())[0]
    al: gl.constexpr = _batch_layouts(gl.num_warps())[1]
    a_full = gl.zeros([16, 16, 32], gl.bfloat16, al)
    acc = gl.zeros([16, 16, 16], gl.float32, mma)
    lo = x_lo.slice(group * 16, 16, 0)
    hi = x_hi.slice(group * 16, 16, 0)
    for i in gl.static_range(INTER // 32):
        if i < 16:
            x = lo.slice(i * 32, 32, 1).load(gl.SliceLayout(1, al))
        else:
            x = hi.slice((i - 16) * 32, 32, 1).load(gl.SliceLayout(1, al))
        a, _ = gl.broadcast(gl.expand_dims(x, 1), a_full)
        acc = gl.amd.cdna4.mfma(a, tiles[i], acc)
    return acc


@gluon.jit
def down_stage(
    mb, task, weights, out, M: gl.constexpr, W: gl.constexpr, OUT: gl.constexpr
):
    """M5 task ``task``: hidden columns ``16 task .. 16 task + 15`` of every
    row's block output, combined into the layer's output streams (arguments
    as ``moe.down_stage``).

    The first chain group's weights issue before the input poll; each later
    group's issue once the group before it computed (a group's tiles take
    160 registers).
    """
    mb.stamp("m5", trace.START)
    routes = moe.routing(mb)
    # The rows run in passes, as moe.py's down stage does.
    for p in gl.static_range(moe.down_passes(mb.plan)):
        _down_pass(
            moe.pass_mailbox(mb, p),
            task,
            moe.pass_routes(routes, p, mb.plan),
            weights,
            out + p * moe.DOWN_PASS_ROWS * (4 * HIDDEN),
            M,
            W,
            OUT,
        )
    mb.stamp("m5", trace.END)


@gluon.jit
def _down_pass(
    mb, task, routes, weights, out, M: gl.constexpr, W: gl.constexpr, OUT: gl.constexpr
):
    """:func:`down_stage` for the rows of ``mb``, a pass's mailbox."""
    if weights.s2 is None:
        R: gl.constexpr = schedule.rows(mb.plan)
        G: gl.constexpr = moe._chain_groups(R)
        tiles = _down_tiles(task, 0, routes[0], weights, R)
        x_lo, x_hi, block = _down_inputs(mb, task, M, W)
        mb.stamp("m5", trace.READY)
        accs = ()
        for g in gl.static_range(G):
            accs += (_down_chain_group(x_lo, x_hi, tiles, g),)
            gl.amd.hint.sched_barrier()
            if g + 1 < G:
                tiles = _down_tiles(task, g + 1, routes[0], weights, R)
        mb.stamp("m5", trace.COMPUTED)
        moe.down_epilogue(mb, task, accs, routes, block, out, OUT, False)
    else:
        _down_pass_fp8(mb, task, routes, weights, out, M, W, OUT)


@gluon.jit
def _down_pass_fp8(
    mb, task, routes, weights, out, M: gl.constexpr, W: gl.constexpr, OUT: gl.constexpr
):
    """:func:`_down_pass` with block-scaled FP8 routed experts. The routed
    chains run on FP8 tiles (:func:`_down_scaled_chain_group`), which hold
    zeros for the shared expert's chains. The shared expert's down
    projection is one GEMV of every row's intermediate by its BF16 weights,
    whose rows then fill those chains (:func:`_with_shared_rows`)."""
    R: gl.constexpr = schedule.rows(mb.plan)
    G: gl.constexpr = moe._chain_groups(R)
    AHEAD: gl.constexpr = min(G, FP8_GROUPS_AHEAD)
    tiles = ()
    scales = ()
    for g in gl.static_range(AHEAD):
        tiles += (_fp8_down_tiles(mb.plan, task, g, routes[0], weights, R),)
        scales += (_down_scales(task, g, routes[0], weights, R),)
    # Both N waves read the task's 16 rows (a GEMV's K-split and N waves fill
    # the CTA's 8 waves, and INTER's 20 k-iterations split 4 ways); the second
    # copy of the result is dropped.
    shared_tiles = bf16.load_row_major_tiles(
        weights.shared_dn,
        nb0=task,
        K=INTER,
        kit0=0,
        KITS=INTER // 32,
        SPLIT=4,
        NW=2,
        GROUP=1,
        GROUP_STRIDE=0,
    )
    x_lo, x_hi, block = _down_inputs(mb, task, M, W)
    mb.stamp("m5", trace.READY)
    accs = ()
    for g in gl.static_range(G):
        accs += (_down_scaled_chain_group(x_lo, x_hi, tiles[g], scales[g], g),)
        gl.amd.hint.sched_barrier()
        if g + AHEAD < G:
            tiles += (_fp8_down_tiles(mb.plan, task, g + AHEAD, routes[0], weights, R),)
            scales += (_down_scales(task, g + AHEAD, routes[0], weights, R),)
    xs, _ = bf16.load_rows(mb, "dnb", TOP_K * INTER, INTER, R)
    shared = bf16.gemv(xs, shared_tiles, FIRST=0, ROWS=R)
    accs = _with_shared_rows(accs, shared, R)
    mb.stamp("m5", trace.COMPUTED)
    moe.down_epilogue(mb, task, accs, routes, block, out, OUT, False)


@gluon.jit
def _with_shared_rows(accs, shared, R: gl.constexpr):
    """``accs`` with the shared expert's chain of each row (rank ``TOP_K``)
    set, in every MFMA row, to that row of ``shared`` (FP32 ``[RP, 32]``,
    :func:`bf16.gemv`'s result: the task's 16 hidden columns, twice)."""
    mma: gl.constexpr = _batch_layouts(gl.num_warps())[0]
    rows = gl.arange(0, shared.shape[0], gl.SliceLayout(1, shared.type.layout))[:, None]
    filled = ()
    for g in gl.static_range(len(accs)):
        acc = accs[g]
        c = g * 16 + gl.arange(0, 16, gl.SliceLayout(1, gl.SliceLayout(2, mma)))
        for r in gl.static_range(R):
            if (r * RANKS + TOP_K) // 16 == g:
                value = gl.sum(gl.where(rows == r, shared, 0.0), axis=0)
                halves = gl.reshape(value, [2, 16])
                half = gl.arange(0, 2, gl.SliceLayout(1, halves.type.layout))[:, None]
                value = gl.sum(gl.where(half == 0, halves, 0.0), axis=0)
                value = gl.convert_layout(value, gl.SliceLayout(0, gl.SliceLayout(1, mma)))
                acc = gl.where(
                    (c == r * RANKS + TOP_K)[:, None, None], value[None, None, :], acc
                )
        filled += (acc,)
    return filled


@gluon.jit
def _down_chain_coords(task, group: gl.constexpr):
    """``(chains [16, 1, 1], rows [1, 32, 16])`` of :func:`_down_tiles`'s B
    tiles for chains ``16 group ..``: each chain index, and each element's
    offset ``(16 task + n) * INTER + k`` in a ``[HIDDEN, INTER]`` weight."""
    bl: gl.constexpr = _batch_layouts(gl.num_warps())[2]
    cb = group * 16 + gl.arange(0, 16, gl.SliceLayout(1, gl.SliceLayout(2, bl)))
    kb = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(2, bl)))
    nb = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(1, bl)))
    rows = (task * 16 + nb)[None, None, :] * INTER + kb[None, :, None]
    return cb, rows


@gluon.jit
def _fp8_down_tiles(
    PLAN: gl.constexpr, task, group: gl.constexpr, experts, weights, R: gl.constexpr
):
    """The routed chains' FP8 tiles of chains ``16 group ..`` of M5 task
    ``task`` from a row-major or an N16/K32-packed ``w2``."""
    if _n16k32(PLAN):
        tiles = _down_routed_tiles_n16k32(task, group, experts, weights, R)
    else:
        tiles = _down_routed_tiles(task, group, experts, weights, R)
    return tiles


@gluon.jit
def _down_routed_tiles_n16k32(
    task, group: gl.constexpr, experts, weights, R: gl.constexpr
):
    """:func:`_down_routed_tiles` from ``w2`` packed into N16/K32 tiles: k-iteration
    ``i`` of chain ``c`` is the 512-byte tile ``(task, i)`` of its expert's bank
    (lane order as in :func:`_up_tiles_n16k32`)."""
    bl: gl.constexpr = _batch_layouts(gl.num_warps())[2]
    cb = group * 16 + gl.arange(0, 16, gl.SliceLayout(1, gl.SliceLayout(2, bl)))
    kb = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(2, bl)))
    nb = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(1, bl)))
    eb = moe._chain_values(experts, cb, R)
    used, _, rank = moe._chain_rows(cb, R)
    routed = (used & (rank < TOP_K))[:, None, None]
    KT: gl.constexpr = INTER // 32
    lane = ((kb // 16) * 256 + kb % 16)[None, :, None] + (nb * 16)[None, None, :]
    base = (
        weights.w2
        + eb.to(gl.int64)[:, None, None] * (HIDDEN * INTER)
        + (task * (KT * 512) + lane)
    )
    tiles = ()
    for i in gl.static_range(KT):
        tiles += (gl.load(base + i * 512, mask=routed, other=0.0),)
    return tiles


@gluon.jit
def _down_routed_tiles(task, group: gl.constexpr, experts, weights, R: gl.constexpr):
    """:func:`_down_tiles` of the routed chains alone, from the FP8 ``w2``:
    the shared expert's chains and chains past the last row load zeros."""
    cb, rows = _down_chain_coords(task, group)
    eb = moe._chain_values(experts, cb, R)
    used, _, rank = moe._chain_rows(cb, R)
    routed = (used & (rank < TOP_K))[:, None, None]
    base = weights.w2 + eb.to(gl.int64)[:, None, None] * (HIDDEN * INTER) + rows
    tiles = ()
    for i in gl.static_range(INTER // 32):
        tiles += (gl.load(base + i * 32, mask=routed, other=0.0),)
    return tiles


@gluon.jit
def _down_scales(task, group: gl.constexpr, experts, weights, R: gl.constexpr):
    """The FP32 inverse scales of chains ``16 group ..`` for M5 task
    ``task``'s 16 hidden columns: one ``[16]`` vector by chain (in the batch
    layout of :func:`_batch_layouts`'s MFMA) per 128-wide K block of INTER.
    The shared expert's chains and chains past the last row hold 0."""
    mma: gl.constexpr = _batch_layouts(gl.num_warps())[0]
    cb = group * 16 + gl.arange(0, 16, gl.SliceLayout(1, gl.SliceLayout(2, mma)))
    eb = moe._chain_values(experts, cb, R)
    used, _, rank = moe._chain_rows(cb, R)
    routed = used & (rank < TOP_K)
    KB: gl.constexpr = INTER // SCALE_BLOCK
    base = (
        weights.s2
        + eb.to(gl.int64) * ((HIDDEN // SCALE_BLOCK) * KB)
        + (task * 16 // SCALE_BLOCK) * KB
    )
    scales = ()
    for k in gl.static_range(KB):
        scales += (gl.load(base + k, mask=routed, other=0.0),)
    return scales


@gluon.jit
def _down_scaled_chain_group(x_lo, x_hi, tiles, scales, group: gl.constexpr):
    """:func:`_down_chain_group` of FP8 E4M3 tiles: each 128-wide K block
    (4 steps) is one MFMA chain from zero, whose FP32 sum times the chain's
    inverse scale of the block (:func:`_down_scales`) joins the result."""
    mma: gl.constexpr = _batch_layouts(gl.num_warps())[0]
    al: gl.constexpr = _batch_layouts(gl.num_warps())[1]
    a_full = gl.zeros([16, 16, 32], gl.bfloat16, al)
    zero = gl.zeros([16, 16, 16], gl.float32, mma)
    acc = zero
    lo = x_lo.slice(group * 16, 16, 0)
    hi = x_hi.slice(group * 16, 16, 0)
    STEPS: gl.constexpr = SCALE_BLOCK // 32
    part = zero
    for i in gl.static_range(INTER // 32):
        if i < 16:
            x = lo.slice(i * 32, 32, 1).load(gl.SliceLayout(1, al))
        else:
            x = hi.slice((i - 16) * 32, 32, 1).load(gl.SliceLayout(1, al))
        a, _ = gl.broadcast(gl.expand_dims(x, 1), a_full)
        part = gl.amd.cdna4.mfma(a, tiles[i].to(gl.bfloat16), part)
        if i % STEPS == STEPS - 1:
            acc = acc + part * scales[i // STEPS][:, None, None]
            part = zero
    return acc


__all__ = [
    "REGIONS",
    "ROW_BLOCKS",
    "UP_BLOCKS",
    "up_tasks",
    "Weights",
    "down_stage",
    "stages",
    "up_stage",
]
