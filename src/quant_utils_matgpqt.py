import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


__all__ = [
    "FakeMatryoshkaLinear",
    "MatryoshkaQuantizer",
    "matryoshka_slice",
    "slice_offset",
    "slice_shift",
    "dequantize",
    "quantize",
]

# Slices keep the top bits; fold truncation bias (2**drop - 1)/2 into zero.


def matryoshka_slice(x: Tensor, master_bitwidth: int, slice_bitwidth: int):
    """Extract the top slice_bitwidth bits."""
    return x >> (master_bitwidth - slice_bitwidth)


def slice_offset(master_bitwidth: int, slice_bitwidth: int) -> float:
    """Correct truncation bias in master-code units."""
    return (2 ** (master_bitwidth - slice_bitwidth) - 1) / 2


def slice_shift(q, master_bitwidth: int, slice_bitwidth: int):
    """Expand slice codes to master-code units."""
    q_slices = matryoshka_slice(q, master_bitwidth, slice_bitwidth)
    return q_slices << (master_bitwidth - slice_bitwidth)


def dequantize(q, scale, zero, master_bitwidth: int, slice_bitwidth: int):
    q_shifted = slice_shift(q, master_bitwidth, slice_bitwidth)
    offset = slice_offset(master_bitwidth, slice_bitwidth)
    # Fold the offset into zero, as in the kernel.
    return scale * (q_shifted - (zero - offset))


def quantize(x, scale, zero, maxq, bit_options, bit_weights):
    """Choose codes by weighted slice error; return the weighted mean residual."""
    master_bitwidth = max(bit_options)
    weights = {b: float((bit_weights or {}).get(b, 1.0)) for b in bit_options}
    weight_norm = sum(weights.values())

    i = torch.arange(maxq + 1, device=x.device, dtype=torch.uint8)
    shape = [maxq + 1] + [1] * x.dim()
    q = i.view(shape).expand(-1, *x.shape)

    x = x.unsqueeze(0)  # Broadcast over candidate codes.

    total_err = 0
    total_residual = 0
    # Preserve descending order for reproducible floating-point sums.
    for b in sorted(bit_options, reverse=True):
        residual = x - dequantize(q, scale, zero, master_bitwidth, b)
        total_residual = total_residual + weights[b] * residual
        total_err = total_err + weights[b] * (residual ** 2)

    qweight = torch.argmin(total_err, dim=0)
    residual = total_residual.gather(0, qweight.unsqueeze(0)).squeeze(0) / weight_norm
    return qweight.to(torch.uint8), residual


class MatryoshkaQuantizer(nn.Module):
    def __init__(self, shape=1):
        super(MatryoshkaQuantizer, self).__init__()
        self.register_buffer("maxq", torch.tensor(0))
        self.register_buffer("scale", torch.zeros(shape))
        self.register_buffer("zero", torch.zeros(shape))

    def configure(
        self,
        bits,
        perchannel=False,
        sym=True,
        norm=2.0,
        grid=100,
        maxshrink=0.8,
        reserved_bins: int = 0,
    ):
        self.bits = bits
        self.maxq = torch.tensor(2**bits - 1 - reserved_bins)
        self.perchannel = perchannel
        self.sym = sym
        self.norm = norm
        self.grid = grid
        self.maxshrink = maxshrink

    def find_params(self, x, weight=False):
        dev = x.device
        self.maxq = self.maxq.to(dev)

        shape = x.shape
        if self.perchannel:
            if weight:
                x = x.flatten(1)
            else:
                if len(shape) == 4:
                    x = x.permute([1, 0, 2, 3])
                    x = x.flatten(1)
                if len(shape) == 3:
                    x = x.reshape((-1, shape[-1])).t()
                if len(shape) == 2:
                    x = x.t()
        else:
            x = x.flatten().unsqueeze(0)

        xmin = x.min(1).values
        xmax = x.max(1).values

        if self.sym:
            # Center every channel, including all-positive groups, on zero.
            xmax = torch.maximum(torch.abs(xmin), xmax)
            xmin = -xmax
        tmp = xmin == xmax
        xmin[tmp] = -1
        xmax[tmp] = +1

        self.scale = (xmax - xmin) / self.maxq
        if self.sym:
            self.zero = torch.full_like(self.scale, (self.maxq + 1) / 2)
        else:
            self.zero = torch.round(-xmin / self.scale)

        if not self.perchannel:
            if weight:
                tmp = shape[0]
            else:
                tmp = shape[1] if len(shape) != 3 else shape[2]
            self.scale = self.scale.repeat(tmp)
            self.zero = self.zero.repeat(tmp)

        if weight:
            shape = [-1] + [1] * (len(shape) - 1)
            self.scale = self.scale.reshape(shape)
            self.zero = self.zero.reshape(shape)
            return
        if len(shape) == 4:
            self.scale = self.scale.reshape((1, -1, 1, 1))
            self.zero = self.zero.reshape((1, -1, 1, 1))
        if len(shape) == 3:
            self.scale = self.scale.reshape((1, 1, -1))
            self.zero = self.zero.reshape((1, 1, -1))
        if len(shape) == 2:
            self.scale = self.scale.unsqueeze(0)
            self.zero = self.zero.unsqueeze(0)

    def _sliced_errors(self, x, scale, zero, bit_options, h, master, maxq):
        """Return per-row errors by bitwidth for candidate scale and zero."""
        s, z = scale.view(-1, 1), zero.view(-1, 1)
        q = torch.clamp(torch.round(x / s + z), 0, maxq).to(torch.uint8)
        out = {}
        for b in sorted(bit_options, reverse=True):
            d = (x - dequantize(q, s, z, master, b)) ** 2
            if h is not None:
                d = d * h
            out[b] = d.sum(1)
        return out

    def find_params_sliced(self, x, bit_options, bit_weights=None, hessian_diag=None,
                           grid=24, zero_grid=4, normalize=False, maxshrink=None):
        """Search shared scale and zero using rounded codes; normalize by default-fit errors."""
        dev = x.device
        self.maxq = self.maxq.to(dev)
        maxq = float(self.maxq)
        master = max(bit_options)
        bw = {b: float((bit_weights or {}).get(b, 1.0)) for b in bit_options}
        h = None if hessian_diag is None else hessian_diag.to(dev).float().view(1, -1)

        xmin, xmax = x.min(1).values, x.max(1).values
        if self.sym:
            # Center all-positive groups on zero too.
            xmax = torch.maximum(xmin.abs(), xmax)
            xmin = -xmax
        flat = xmin == xmax
        xmin = torch.where(flat, -torch.ones_like(xmin), xmin)
        xmax = torch.where(flat, torch.ones_like(xmax), xmax)

        # Search zero over one coarse step; symmetric quantization fixes zero.
        drop = master - min(bit_options)
        step = float(2 ** drop)
        n_zero = zero_grid if (drop > 0 and not self.sym) else 1

        best = torch.full_like(xmin, float("inf"))
        best_scale, best_zero = torch.empty_like(xmin), torch.empty_like(xmin)
        norms = None
        shrink = self.maxshrink if maxshrink is None else maxshrink
        for i in range(grid):
            p = 1.0 - i * (1.0 - shrink) / max(grid - 1, 1)
            scale = (p * (xmax - xmin)) / maxq
            scale = torch.where(scale > 0, scale, torch.ones_like(scale))
            base = (torch.full_like(scale, (maxq + 1) / 2) if self.sym
                    else torch.round(-p * xmin / scale))
            for k in range(n_zero):
                zero = base + k * step / n_zero
                errs = self._sliced_errors(x, scale, zero, bit_options, h, master, maxq)
                if norms is None:
                    # First candidate matches find_params; use its errors for normalization.
                    norms = ({b: e.clamp_min(torch.finfo(torch.float32).tiny)
                              for b, e in errs.items()} if normalize
                             else {b: torch.ones_like(e) for b, e in errs.items()})
                err = sum(bw[b] * errs[b] / norms[b] for b in errs)
                take = err < best
                best = torch.where(take, err, best)
                best_scale = torch.where(take, scale, best_scale)
                best_zero = torch.where(take, zero, best_zero)

        self.scale = best_scale.view(-1, 1)
        self.zero = best_zero.view(-1, 1)

    def quantize(self, x, bitwidth_options, bitwidth_weights=None):
        if self.ready():
            return quantize(
                x, self.scale, self.zero, self.maxq, bitwidth_options, bitwidth_weights
            )
        return x

    def dequantize(self, x, master_bitwidth, slice_bitwidth):
        if self.ready():
            return dequantize(x, self.scale, self.zero, master_bitwidth, slice_bitwidth)
        return x

    def enabled(self):
        return self.maxq > 0

    def ready(self):
        return torch.all(self.scale != 0)


class FakeMatryoshkaLinear(nn.Module):

    def __init__(
        self, qweight, scale, zero, bias=None, perm=None, master_bitwidth=8, slice_bitwidth=8
    ) -> None:
        assert (
            slice_bitwidth <= master_bitwidth
        ), "slice_bits must be less than or equal to max_bits"
        super().__init__()
        self.master_bitwidth = master_bitwidth
        self.slice_bitwidth = slice_bitwidth
        self.in_features = qweight.shape[1]
        self.out_features = qweight.shape[0]
        self.perm = perm
        if perm is not None:
            self.invperm = perm.argsort()
        else:
            self.invperm = None

        self.register_buffer("qweight", qweight)
        self.scale = nn.Parameter(scale)
        self.register_buffer("zero", zero)

        if bias is not None:
            self.bias = nn.Parameter(bias)
        else:
            self.register_parameter("bias", None)

    def get_weight(self):
        qweight = self.qweight

        scale = self.scale.view(qweight.shape[0], -1, 1)
        zero = self.zero.view(qweight.shape[0], -1, 1)

        num_groups = scale.shape[1]
        weight = dequantize(
            qweight.view(qweight.shape[0], num_groups, -1),
            scale,
            zero,
            self.master_bitwidth,
            self.slice_bitwidth,
        ).view_as(qweight)
        return weight

    def forward(self, input: torch.Tensor):
        if self.perm is not None:
            input = input[..., self.perm]
        weight = self.get_weight()
        out = F.linear(input, weight, self.bias)
        return out
