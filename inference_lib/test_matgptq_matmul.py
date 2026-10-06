import os

import torch
import pytest
import torch.nn.functional as F

from matgptq_cuda.matgptq_linear import MatGPTQLinear

# ── Deterministic / precision settings ──────────────────────────────────────
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


def slice_code_zero(bitwidth: int) -> float:
    """Mirror of ``slice_code_zero`` in csrc/include/common.cuh: the symmetric zero,
    recentred on the bin that dropping the low 8 - bitwidth master bits truncates to."""
    return float(1 << (bitwidth - 1)) - 0.5 + 0.5 / (1 << (8 - bitwidth))


@pytest.mark.parametrize("seed", [1])
@pytest.mark.parametrize("do_round", [True])
@pytest.mark.parametrize("bitwidth", [2, 3, 4, 6, 8])
# 16 exercises the warp-MMA path.
@pytest.mark.parametrize("n_out_features", [16, 64])
# 1152 = 9 * 128 is not a multiple of any reduction-split stage width (256/512): it
# pins the dispatch to splits whose stages divide n, which the kernel has no tail for.
@pytest.mark.parametrize("n_in_features", [128, 384, 1024, 1152, 4096, 8192])
# Batches 1-4 exercise direct-load MMA, including short reductions and inactive warps;
# batches 3/4 also exercise the tensor-core fallback on short inputs. Batch 8
# uses its full 8-row tile, 16 its 16-row tile and 32 the halved 32-row tile.
@pytest.mark.parametrize("batch_size", [1, 2, 3, 4, 8, 16, 32])
@pytest.mark.parametrize("group_size", [-1, 32, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_matgptq_matmul_random(
    seed: int,
    do_round: bool,
    bitwidth: int,
    n_out_features: int,
    n_in_features: int,
    batch_size: int,
    group_size: int,
    dtype: torch.dtype,
):
    torch.random.manual_seed(seed)

    gs = group_size if group_size != -1 else n_in_features

    qweights: torch.Tensor = torch.randint(0, 2 ** min(8, bitwidth), (n_out_features, n_in_features), dtype=torch.uint8)
    scales: torch.Tensor = torch.rand(n_out_features, n_in_features // gs, dtype=dtype)
    x: torch.Tensor = torch.randn(batch_size, n_in_features, dtype=dtype)

    if do_round:
        scales, x = scales.round(), x.round()

    code_zero: float = slice_code_zero(bitwidth)
    weight_dq: torch.Tensor = ((qweights.to(dtype=dtype).unflatten(dim=-1, sizes=(-1, gs)) - code_zero) * scales.to(dtype=dtype)[..., None]).flatten(start_dim=-2) * (2 ** (8 - bitwidth))
    weight_dq, x = weight_dq.cuda(), x.cuda()

    matgptq_linear = MatGPTQLinear(qweights, scales, bitwidth, group_size)

    y_true: torch.Tensor = F.linear(x.to(dtype=weight_dq.dtype), weight_dq)
    y: torch.Tensor = matgptq_linear(x)
    torch.cuda.synchronize()

    assert torch.allclose(y, y_true), f"FAILED  m={n_out_features} n={batch_size} k={n_in_features} dtype={dtype} group_size={group_size} bits={bitwidth}"


@pytest.mark.parametrize("bitwidth", [2, 3, 4, 6, 8])
@pytest.mark.parametrize("group_size", [-1, 32, 128])
@pytest.mark.parametrize("batch_size", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("n_out_features", [48, 272])
def test_small_batch_fractional_inputs(bitwidth, group_size, batch_size, dtype, n_out_features):
    """Exercise FP32 accumulation with non-integral scales and activations."""
    torch.manual_seed(17)
    # 48 rows fit in one partial 64-row group; 272 leave a partial group after four full ones.
    # Both leave partial warp/block groups and have a partial K-warp iteration.
    m, n = n_out_features, 1152
    gs = n if group_size == -1 else group_size
    q = torch.randint(0, 2**bitwidth, (m, n), dtype=torch.uint8)
    scales = (0.01 + 0.02 * torch.rand(m, n // gs)).to(dtype)
    x = torch.randn(batch_size, n, device="cuda", dtype=dtype)
    weight = (
        (q.to(dtype).view(m, -1, gs) - slice_code_zero(bitwidth))
        * scales[..., None]
    ).view(m, n).cuda() * 2 ** (8 - bitwidth)
    reference = F.linear(x.float(), weight.float())
    result = MatGPTQLinear(q, scales, bitwidth, group_size)(x)
    # The existing dequantizer folds the centre into a half/bfloat16 FMA, and
    # whole-row scales into the FP32 epilogue. Those round differently from the
    # dense reference. Use a relative L2 bound, robust near cancelling outputs.
    relative_error = torch.linalg.vector_norm(result.float() - reference) / torch.linalg.vector_norm(reference)
    tolerance = 0.003 if dtype == torch.float16 else 0.025
    assert torch.isfinite(result).all()
    assert relative_error.item() < tolerance


@pytest.mark.parametrize("bitwidth", [2, 3, 4, 6, 8])
@pytest.mark.parametrize("group_size", [-1, 32, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_kernel_matches_python_slice_of_master_code(
    bitwidth: int,
    group_size: int,
    dtype: torch.dtype,
):
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from src.quant_utils_matgpqt import dequantize, matryoshka_slice

    torch.random.manual_seed(7)
    MASTER = 8
    n_out_features, n_in_features, batch_size = 64, 1024, 8
    gs = group_size if group_size != -1 else n_in_features
    groups = n_in_features // gs

    master = torch.randint(0, 2**MASTER, (n_out_features, n_in_features), dtype=torch.uint8)
    scales = torch.rand(n_out_features, groups, dtype=dtype).round()
    x = torch.randn(batch_size, n_in_features, dtype=dtype).round().cuda()

    # The kernel has no zero-point tensor: it assumes the symmetric 2**(master-1).
    zero = torch.full((n_out_features, groups, 1), float(1 << (MASTER - 1)), dtype=dtype)
    weight_ref = dequantize(
        master.view(n_out_features, groups, -1),
        scales.view(n_out_features, groups, 1),
        zero,
        MASTER,
        bitwidth,
    ).view(n_out_features, n_in_features).cuda()

    sliced = matryoshka_slice(master, MASTER, bitwidth)
    y = MatGPTQLinear(sliced, scales, bitwidth, group_size)(x)
    y_ref = F.linear(x, weight_ref)
    torch.cuda.synchronize()

    assert torch.allclose(y, y_ref), (
        f"FAILED bits={bitwidth} group_size={group_size} dtype={dtype}"
    )


# The shapes above are too small to reach most of the batched dispatch: the tile,
# WARPS_M grouping and WARPS_K split all depend on m (occupancy-driven), and the 32/64
# tiles and wide-rows grouping (m >= 16384) need tall layers. These real layer shapes
# take every route. Power-of-two scales and small-integer activations make every
# dequantized weight and every partial sum exact, and each output is written once with
# RN rounding, so the kernel must match the fp64 reference bit-for-bit.
_ROUTE_SHAPES = [(4096, 4096), (6144, 4096), (14336, 4096), (28672, 4096), (4096, 14336), (4112, 4096), (48, 1152)]
_ROUTE_BATCHES = [1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 257]
_packed_cache = {}


def _exact_case(m, n, bitwidth, group_size, dtype):
    key = (m, n, bitwidth, group_size, dtype)
    if key not in _packed_cache:
        _packed_cache.clear()  # one shape at a time keeps memory flat
        g = torch.Generator().manual_seed(m * 31 + n + bitwidth)
        gs = n if group_size == -1 else group_size
        q = torch.randint(0, 2**bitwidth, (m, n), dtype=torch.uint8, generator=g)
        scales = torch.pow(2.0, -torch.randint(3, 7, (m, n // gs), generator=g).double()).to(dtype)
        x = torch.randint(-2, 3, (max(_ROUTE_BATCHES), n), generator=g).to(dtype).cuda()
        layer = MatGPTQLinear(q, scales, bitwidth, group_size)
        # fp64 reference in row chunks, so tall layers need ~130 MB of headroom, not ~2 GB
        reference = torch.empty(x.shape[0], m, dtype=torch.float64, device="cuda")
        for r0 in range(0, m, 4096):
            r1 = min(m, r0 + 4096)
            weight = ((q[r0:r1].cuda().double().view(r1 - r0, -1, gs) - slice_code_zero(bitwidth))
                      * scales[r0:r1].cuda().double()[..., None]).view(r1 - r0, n) * 2 ** (8 - bitwidth)
            reference[:, r0:r1] = x.double() @ weight.T
        reference = reference.to(dtype)
        _packed_cache[key] = (layer, x, reference)
    return _packed_cache[key]


# Stacked parametrize varies the top decorator fastest: batch innermost reuses each packed layer.
@pytest.mark.parametrize("batch_size", _ROUTE_BATCHES)
@pytest.mark.parametrize("group_size", [-1, 32, 128])
@pytest.mark.parametrize("bitwidth", [2, 3, 4, 6, 8])
@pytest.mark.parametrize("m_n", _ROUTE_SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_real_shapes_every_route_exact(batch_size, group_size, bitwidth, m_n, dtype):
    m, n = m_n
    layer, x, reference = _exact_case(m, n, bitwidth, group_size, dtype)
    y = layer(x[:batch_size])
    torch.cuda.synchronize()
    assert torch.equal(y, reference[:batch_size]), (
        f"m={m} n={n} batch={batch_size} bits={bitwidth} gs={group_size} dtype={dtype}: "
        f"{int((y != reference[:batch_size]).sum())} outputs differ"
    )


# Per-group zero points in the kernel (Weight_t::has_zero). The zero z is in master codes:
# a weight is scale * (master-bin centre - z), with the symmetric 128 as the default. In
# fp16 every intermediate stays exact for integer zeros (the decoded zero is a multiple of
# 1/32 below 16, or a half-integer below 256), so on the exact inputs the kernel must match
# the fp64 reference bit for bit, on every route; bf16 rounds the zero-shifted weights.
_ZERO_SHAPES = [(4096, 4096), (28672, 4096), (4112, 4096), (48, 1152)]
_ZERO_BATCHES = [1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64]


@pytest.mark.parametrize("batch_size", _ZERO_BATCHES)
@pytest.mark.parametrize("group_size", [-1, 32, 128])
@pytest.mark.parametrize("bitwidth", [2, 3, 4, 6, 8])
@pytest.mark.parametrize("m_n", _ZERO_SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_zero_points_every_route(batch_size, group_size, bitwidth, m_n, dtype):
    m, n = m_n
    key = ("zero", m, n, bitwidth, group_size, dtype)
    if key not in _packed_cache:
        _packed_cache.clear()
        g = torch.Generator().manual_seed(m * 7 + n + bitwidth)
        gs = n if group_size == -1 else group_size
        q = torch.randint(0, 2**bitwidth, (m, n), dtype=torch.uint8, generator=g)
        scales = torch.pow(2.0, -torch.randint(3, 7, (m, n // gs), generator=g).double()).to(dtype)
        zeros = torch.randint(0, 256, (m, n // gs), generator=g).to(dtype)
        x = torch.randint(-2, 3, (max(_ZERO_BATCHES), n), generator=g).to(dtype).cuda()
        layer = MatGPTQLinear(q, scales.cuda(), bitwidth, group_size, zeros.cuda())
        centre = slice_code_zero(bitwidth) * 2 ** (8 - bitwidth) - 128  # MSB recentring, master codes
        reference = torch.empty(x.shape[0], m, dtype=torch.float64, device="cuda")
        for r0 in range(0, m, 4096):
            r1 = min(m, r0 + 4096)
            codes = q[r0:r1].cuda().double().view(r1 - r0, -1, gs) * 2 ** (8 - bitwidth)
            weight = ((codes - centre - zeros[r0:r1].cuda().double()[..., None])
                      * scales[r0:r1].cuda().double()[..., None]).view(r1 - r0, n)
            reference[:, r0:r1] = x.double() @ weight.T
        _packed_cache[key] = (layer, x, reference)
    layer, x, reference = _packed_cache[key]
    y = layer(x[:batch_size])
    ref = reference[:batch_size]
    torch.cuda.synchronize()
    if dtype == torch.float16:
        assert torch.equal(y, ref.to(dtype)), (
            f"m={m} n={n} batch={batch_size} bits={bitwidth} gs={group_size}: "
            f"{int((y != ref.to(dtype)).sum())} outputs differ")
    else:
        # bf16's 8-bit significand cannot hold (code - zero) * scale exactly for arbitrary zeros:
        # measured 1.6e-3 to 5.6e-3 here, and ~3e-3 on realistic data, as correcting outside the kernel
        err = torch.linalg.vector_norm(y.double() - ref) / torch.linalg.vector_norm(ref)
        assert err < 1e-2, f"m={m} n={n} batch={batch_size} bits={bitwidth} gs={group_size}: rel err {err:.2e}"


@pytest.mark.parametrize("bitwidth", [2, 3, 4, 6, 8])
@pytest.mark.parametrize("group_size", [-1, 32, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch_size", [1, 4, 8, 16, 64])
def test_zero_points_of_128_match_symmetric(bitwidth, group_size, dtype, batch_size):
    """All-128 zeros take the zero-point kernels, which always fold the zero into one hfma2;
    on exact inputs they must reproduce the symmetric kernels bit for bit."""
    g = torch.Generator().manual_seed(bitwidth + batch_size)
    m, n = 4096, 4096
    gs = n if group_size == -1 else group_size
    q = torch.randint(0, 2**bitwidth, (m, n), dtype=torch.uint8, generator=g)
    scales = torch.pow(2.0, -torch.randint(3, 7, (m, n // gs), generator=g).double()).to(dtype).cuda()
    x = torch.randint(-2, 3, (batch_size, n), generator=g).to(dtype).cuda()
    symmetric = MatGPTQLinear(q, scales, bitwidth, group_size)(x)
    with_zeros = MatGPTQLinear(q, scales, bitwidth, group_size, torch.full(scales.shape, 128.0))(x)
    torch.cuda.synchronize()
    assert torch.equal(symmetric, with_zeros)


# The packing is MSB-first, so a buffer packed from the top R bits of the master serves
# every narrower width by reading a prefix of its bit planes. Switched at run time, each
# width must give exactly the output of that slice packed on its own and the exact fp64
# reference of the MSB slice; truncate_ must keep serving the widths it retains.
@pytest.mark.parametrize("batch_size", [1, 3, 5, 16, 64])
@pytest.mark.parametrize("group_size", [-1, 32, 128])
@pytest.mark.parametrize("held", [8, 6, 4])
@pytest.mark.parametrize("m_n", [(1024, 4096), (272, 1152), (4112, 4096)], ids=lambda s: f"{s[0]}x{s[1]}")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_runtime_slicing_matches_packed_slice(batch_size, group_size, held, m_n, dtype):
    m, n = m_n
    g = torch.Generator().manual_seed(m + n + held + group_size)
    gs = n if group_size == -1 else group_size
    master = torch.randint(0, 256, (m, n), dtype=torch.uint8, generator=g)
    scales = torch.pow(2.0, -torch.randint(3, 7, (m, n // gs), generator=g).double()).to(dtype)
    x = torch.randint(-2, 3, (batch_size, n), generator=g).to(dtype).cuda()
    layer = MatGPTQLinear(master >> (8 - held), scales, held, group_size)

    widths = [b for b in (2, 3, 4, 6, 8) if b <= held]
    for bits in widths:
        layer.bitwidth = bits
        y = layer(x)
        sliced = master >> (8 - bits)
        y_own = MatGPTQLinear(sliced, scales, bits, group_size)(x)
        weight = ((sliced.double().view(m, -1, gs) - slice_code_zero(bits))
                  * scales.double()[..., None]).view(m, n) * 2 ** (8 - bits)
        reference = (x.double().cpu() @ weight.T).to(dtype)
        torch.cuda.synchronize()
        assert torch.equal(y, y_own), f"held={held} bits={bits}: run-time slice != own packing"
        assert torch.equal(y.cpu(), reference), f"held={held} bits={bits}: != fp64 reference"

    # keep only the lowest two widths' planes, then serve them from the smaller buffer
    keep = widths[1] if len(widths) > 1 else widths[0]
    before = {b: None for b in widths if b <= keep}
    for b in before:
        layer.bitwidth = b
        before[b] = layer(x)
    layer.truncate_(keep)
    assert layer.packed_bitwidth == keep
    assert layer.matgptq_qweight.numel() == keep * m * n // 32
    for b, y_before in before.items():
        layer.bitwidth = b
        assert torch.equal(layer(x), y_before), f"truncate_({keep}) changed the {b}-bit output"
    with pytest.raises(ValueError):
        layer.bitwidth = widths[-1] if widths[-1] > keep else 8


def test_runtime_slicing_guards():
    m, n = 64, 1024
    master = torch.randint(0, 256, (m, n), dtype=torch.uint8)
    scales = torch.ones(m, n // 128, dtype=torch.float16)
    with pytest.raises(RuntimeError, match="4-bit codes"):
        MatGPTQLinear(master, scales, 4, 128)  # 8-bit codes declared as 4-bit
    layer = MatGPTQLinear(master >> 4, scales, 4, 128)
    with pytest.raises(ValueError):
        layer.bitwidth = 6  # more planes than held
    with pytest.raises(ValueError):
        layer.bitwidth = 5  # no kernel for 5 bits


def test_empty_batch():
    m, n = 64, 1024
    layer = MatGPTQLinear(torch.randint(0, 16, (m, n), dtype=torch.uint8), torch.ones(m, n // 128, dtype=torch.float16), 4, 128)
    y = layer(torch.empty(0, n, dtype=torch.float16, device="cuda"))
    torch.cuda.synchronize()  # a launch with an empty grid would surface its error here
    assert y.shape == (0, m)
