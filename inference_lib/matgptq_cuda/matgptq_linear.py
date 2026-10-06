import torch
from enum import IntEnum

import matgptq_cuda

class MatGTPQ_FeatureFlags(IntEnum):
    SYNC = 0
    ASYNC = 1
    IS_BF16 = 2

SERVABLE_BITWIDTHS = (2, 3, 4, 6, 8)


class MatGPTQLinear(torch.nn.Module):

    def __init__(
            self,
            qweight: torch.Tensor,
            scales: torch.Tensor,
            bitwidth: int,
            group_size: int,
            zeros: torch.Tensor | None = None,
    ):
        """qweight: bitwidth-bit codes, the MSB prefix of an 8-bit master (master >> (8 - bitwidth)).
        zeros: per-group zero points in master codes, shaped like scales (default: the symmetric 128)."""
        super().__init__()
        self.n_out_features: int = qweight.shape[0]
        self.n_in_features: int = qweight.shape[1]
        # Bit planes held. The packing is MSB-first, so they serve every width up to
        # this one: set `bitwidth` to switch at run time, `truncate_` to free planes.
        self.packed_bitwidth: int = bitwidth
        self._bitwidth: int = bitwidth
        self.group_size: int = group_size

        self.flag: int = (
            MatGTPQ_FeatureFlags.ASYNC
            + MatGTPQ_FeatureFlags.IS_BF16 * (scales.dtype == torch.bfloat16)
        )

        self.matgptq_qweight: torch.Tensor = torch.nn.Parameter(
            torch.ops.matgptq_cuda.pack_matgptq_qweights(
                qweight, 
                self.n_out_features, 
                self.n_in_features, 
                self.bitwidth, 
                self.group_size, 
                self.flag), 
            requires_grad=False)
        self.matgptq_scales: torch.Tensor = torch.nn.Parameter(
            torch.ops.matgptq_cuda.reorder_matgptq_scales(
                scales, 
                self.n_out_features, 
                self.n_in_features, 
                self.group_size
            ), 
            requires_grad=False
        )
        self.matgptq_zeros: torch.Tensor | None = None if zeros is None else torch.nn.Parameter(
            torch.ops.matgptq_cuda.reorder_matgptq_scales(
                zeros.to(scales.dtype).reshape(scales.shape), self.n_out_features, self.n_in_features, self.group_size),
            requires_grad=False)

    @property
    def bitwidth(self) -> int:
        return self._bitwidth

    @bitwidth.setter
    def bitwidth(self, bitwidth: int) -> None:
        if bitwidth not in SERVABLE_BITWIDTHS:
            raise ValueError(f"bitwidth must be one of {SERVABLE_BITWIDTHS}, got {bitwidth}")
        if bitwidth > self.packed_bitwidth:
            raise ValueError(f"only {self.packed_bitwidth} bit planes are held, cannot serve {bitwidth} bits")
        self._bitwidth = bitwidth

    @torch.no_grad()
    def truncate_(self, bitwidth: int) -> "MatGPTQLinear":
        """Keep only the top `bitwidth` bit planes (a prefix of the packing)."""
        self.bitwidth = min(self._bitwidth, bitwidth)  # validates the width
        if bitwidth not in SERVABLE_BITWIDTHS or bitwidth > self.packed_bitwidth:
            raise ValueError(f"cannot truncate {self.packed_bitwidth} planes to {bitwidth}")
        plane_words = self.n_out_features * self.n_in_features // 32
        self.matgptq_qweight = torch.nn.Parameter(
            self.matgptq_qweight[: bitwidth * plane_words].clone(), requires_grad=False)
        self.packed_bitwidth = bitwidth
        return self

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.ops.matgptq_cuda.matmul_matgptq(
            x,
            self.matgptq_qweight,
            self.matgptq_scales,
            self.n_out_features,
            self.n_in_features,
            self.bitwidth,
            self.group_size,
            self.flag,
            self.matgptq_zeros,
        )
        return out
