import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


__all__ = ["GPTQLinear"]


def pack4to8(x: Tensor):
    return 16 * x[..., : x.shape[-1] // 2] + x[..., x.shape[-1] // 2 :]


def pack8to4(x: Tensor):
    return torch.cat([x // 16, x % 16], dim=-1)


def quantize_dequantize(x, scale, zero, maxq, eps=1e-9):
    q = torch.clamp(torch.round(x / scale.clamp_min(eps) + zero), 0, maxq)
    return scale * (q - zero)


def quantize(x, scale, zero, maxq, eps=1e-9):
    q = torch.clamp(torch.round(x / scale.clamp_min(eps) + zero), 0, maxq)
    return q


def dequantize(x, scale, zero):
    return scale * (x - zero)


class Quantizer(nn.Module):
    def __init__(self, shape=1):
        super(Quantizer, self).__init__()
        self.register_buffer("maxq", torch.tensor(0))
        self.register_buffer("scale", torch.zeros(shape))
        self.register_buffer("zero", torch.zeros(shape))

    def configure(
        self,
        bits,
        perchannel=False,
        sym=True,
        mse=False,
        norm=2.0,
        grid=100,
        maxshrink=0.8,
        reserved_bins: int = 0,
    ):
        self.bits = bits
        self.maxq = torch.tensor(2**bits - 1 - reserved_bins)
        self.perchannel = perchannel
        self.sym = sym
        # Search range shrinkage per row to minimize sum |x - Q(x)|**norm.
        self.mse = mse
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

        if self.mse:
            self._mse_search(x, xmin, xmax)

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

    @torch.no_grad()
    def _mse_search(self, x, xmin, xmax):
        """Search per-row shrinkage to minimize sum |x - Q(x)|**norm; include the default fit."""
        maxq = float(self.maxq)
        best = torch.full_like(xmin, float("inf"))
        best_scale, best_zero = self.scale.clone(), self.zero.clone()
        steps = max(int(round(self.maxshrink * self.grid)), 1)
        for i in range(steps):
            p = 1.0 - i / self.grid
            xmin1, xmax1 = p * xmin, p * xmax
            scale1 = (xmax1 - xmin1) / maxq
            scale1 = torch.where(scale1 > 0, scale1, torch.ones_like(scale1))
            zero1 = self.zero if self.sym else torch.round(-xmin1 / scale1)
            q = quantize_dequantize(x, scale1.unsqueeze(1), zero1.unsqueeze(1), maxq)
            err = (q - x).abs_().pow_(self.norm).sum(1)
            take = err < best
            best = torch.where(take, err, best)
            best_scale = torch.where(take, scale1, best_scale)
            best_zero = torch.where(take, zero1, best_zero)
        self.scale, self.zero = best_scale, best_zero

    def quantize_dequantize(self, x):
        if self.ready():
            return quantize_dequantize(x, self.scale, self.zero, self.maxq)
        return x

    def quantize(self, x):
        if self.ready():
            return quantize(x, self.scale, self.zero, self.maxq)
        return x

    def dequantize(self, x):
        if self.ready():
            return dequantize(x, self.scale, self.zero)
        return x

    def enabled(self):
        return self.maxq > 0

    def ready(self):
        return torch.all(self.scale != 0)


class GPTQLinear(nn.Module):

    def __init__(self, qweight, scale, zero, bias=None, perm=None, bits=8) -> None:
        assert bits in [4, 8]
        super().__init__()
        self.bits = bits
        self.in_features = qweight.shape[1]
        self.out_features = qweight.shape[0]
        self.perm = perm
        if perm is not None:
            self.invperm = perm.argsort()
        else:
            self.invperm = None

        if bits == 4:
            qweight = pack4to8(qweight)
        self.register_buffer("qweight", qweight)
        self.scale = nn.Parameter(scale)
        self.register_buffer("zero", zero)

        if bias is not None:
            self.bias = nn.Parameter(bias)
        else:
            self.register_parameter("bias", None)

    def get_weight(self):
        qweight = self.qweight
        if self.bits == 4:
            qweight = pack8to4(qweight)

        scale = self.scale.view(qweight.shape[0], -1, 1)
        zero = self.zero.view(qweight.shape[0], -1, 1)

        num_groups = scale.shape[1]
        weight = dequantize(qweight.view(qweight.shape[0], num_groups, -1), scale, zero).view_as(qweight)
        return weight

    def forward(self, input: torch.Tensor):
        if self.perm is not None:
            input = input[..., self.perm]
        weight = self.get_weight()
        out = F.linear(input, weight, self.bias)
        return out
