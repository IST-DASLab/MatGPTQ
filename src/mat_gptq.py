from typing import Tuple, Optional, List, Dict

import torch
import torch.nn as nn
import torch.distributed as dist
from torch import Tensor
from torch.nn.modules.conv import _ConvNd

from src import dist_utils
from src import model_utils
from src import linalg_utils as linalg_utils
from src.quant_utils_matgpqt import MatryoshkaQuantizer


torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


class MatGPTQ:
    """GPTQ with shared codes and weighted error feedback across bitwidths."""

    def __init__(
        self,
        layer: nn.Module,
        bitwidth_options: List[int],
        bitwidth_weights: Dict[int, float],
        perchannel: bool = True,
        group_size: Optional[int] = None,
        sym: bool = False,
        rel_damp: float = 1e-2,
        block_size: int = None,
        act_order: bool = False,
        scale_search: bool = False,
        scale_search_grid: Optional[int] = None,
        scale_search_zero_grid: int = 4,
        scale_search_maxshrink: Optional[float] = None,
        scale_search_normalize: bool = False,
        verbose: bool = False,
    ):
        assert max(bitwidth_options) <= 8, "Master bitwidth cannot exceed 8 bits."
        self._validate_layer(layer)
        self.layer = layer
        self.W = self.layer.weight
        self.d_row, self.d_col = model_utils.get_number_of_rows_and_cols(layer)
        self.master_bitwidth = max(bitwidth_options)
        self.bitwidth_options = bitwidth_options
        self.bitwidth_weights = bitwidth_weights
        self.rel_damp = rel_damp
        self.block_size = block_size or self.d_col
        self.act_order = act_order
        self.group_size = group_size
        self.scale_search = scale_search
        self.scale_search_zero_grid = scale_search_zero_grid
        self.scale_search_normalize = scale_search_normalize
        # Empirical shrink defaults: symmetric search has no zero adjustment.
        self.scale_search_grid = scale_search_grid or (32 if sym else 24)
        self.scale_search_maxshrink = (
            (0.12 if sym else 0.25)
            if scale_search_maxshrink is None
            else scale_search_maxshrink
        )
        self.quantizer = MatryoshkaQuantizer()
        self.quantizer.configure(bits=self.master_bitwidth, perchannel=perchannel, sym=sym)
        self.W_device = self.W.device
        self.W_dtype = self.W.dtype
        self.W_shape = self.W.shape
        self.H = None
        self.hessian_diag = None
        self.num_samples = 0
        self.verbose = verbose

    @staticmethod
    def _validate_layer(layer):
        assert isinstance(
            layer, (nn.Linear, _ConvNd)
        ), "OBC supports only linear and convolutional layers."

    @torch.no_grad()
    def update(self, input: Tensor) -> None:
        """Update the Hessian estimate from layer inputs."""
        batch_size = input.shape[0]
        if self.H is None:
            self.H = torch.zeros(
                (self.d_col, self.d_col), device=input.device, dtype=torch.float32
            )
        if isinstance(self.layer, nn.Linear):
            input = input.reshape(-1, input.shape[-1])
        else:
            unfold = nn.Unfold(
                self.layer.kernel_size,
                dilation=self.layer.dilation,
                padding=self.layer.padding,
                stride=self.layer.stride,
            )
            input = unfold(input)
            input = input.transpose(1, 2).flatten(0, 1)
        input = input.float()
        beta = self.num_samples / (self.num_samples + batch_size)
        alpha = 2.0 / (self.num_samples + batch_size)
        self.H.addmm_(input.T, input, beta=beta, alpha=alpha)
        self.num_samples += batch_size

    def reset(self) -> None:
        self.W = self.layer.weight
        self.H = None
        self.hessian_diag = None
        self.num_samples = 0
        torch.cuda.empty_cache()

    @torch.no_grad()
    def quantization_pre_step(self) -> None:
        """Regularize the Hessian and reshape weights."""
        assert (
            self.H is not None
        ), "One has to process at least one sample of calibration data to run pruning"
        if dist_utils.is_dist_available_and_initialized():
            dist.all_reduce(self.H, op=dist.ReduceOp.AVG)
        pruned_ids = torch.diag(self.H) == 0
        self.H[pruned_ids, pruned_ids] = 1
        # Score search candidates with the undamped diagonal; pruned channels weigh zero.
        self.hessian_diag = torch.diag(self.H).clone()
        self.hessian_diag[pruned_ids] = 0
        damp = self.rel_damp * torch.diag(self.H).mean()
        self.H[range(self.d_col), range(self.d_col)] += damp
        self.W = self.W.clone().float()
        if isinstance(self.layer, _ConvNd):
            self.W = self.W.flatten(1, -1)
        self.W[:, pruned_ids] = 0
        self.pre_step_completed = True

    @torch.no_grad()
    def step(self) -> Tuple[dict, dict, dict, Optional[Tensor]]:
        d_row, d_col, block_size, device, dtype = (
            self.d_row,
            self.d_col,
            self.block_size,
            self.W_device,
            self.W_dtype,
        )
        group_size = self.group_size or d_col
        num_groups = d_col // group_size

        qweight = torch.empty(d_row, d_col, device=device, dtype=torch.uint8)
        scale = torch.empty(d_row, num_groups, device=device, dtype=dtype)
        zero = torch.empty(d_row, num_groups, device=device, dtype=dtype)

        perm = None
        if self.act_order:
            perm = torch.argsort(torch.diag(self.H), descending=True)
            self.W.data = self.W[:, perm]
            self.H.data = self.H[perm, :][:, perm]
            # Match search weights to the permuted columns.
            self.hessian_diag = self.hessian_diag[perm]

        if dist_utils.is_main():
            w, H_inv_cho = self._prepare()

            quantizer = self.quantizer
            if not quantizer.ready():
                # Grouped quantization refits before the first column.
                quantizer.find_params(w, weight=True)

            if not self.group_size:
                self._find_params(w, slice(0, d_col))
                scale[:, 0] = quantizer.scale.flatten()
                zero[:, 0] = quantizer.zero.flatten()

            for c1 in range(0, d_col, block_size):
                c2 = min(c1 + block_size, d_col)
                ncols = c2 - c1
                w_blk = w[:, c1:c2].clone()
                errs = torch.zeros_like(w_blk)
                H_inv_cho_blk = H_inv_cho[c1:c2, c1:c2]
                for i in range(ncols):
                    w_ci = w_blk[:, i]
                    d = H_inv_cho_blk[i, i]

                    if self.group_size and (c1 + i) % group_size == 0:
                        cols = slice(c1 + i, c1 + i + group_size)
                        self._find_params(w[:, cols], cols)
                        scale[:, (c1 + i) // group_size] = quantizer.scale.flatten()
                        zero[:, (c1 + i) // group_size] = quantizer.zero.flatten()

                    q, residual = quantizer.quantize(
                        w_ci.unsqueeze(1), self.bitwidth_options, self.bitwidth_weights
                    )
                    qweight[:, c1 + i] = q.flatten()
                    # quantize already averages residuals over bitwidths.
                    err = residual.flatten() / d

                    w[:, c1 + i] = quantizer.dequantize(
                        q, self.master_bitwidth, self.master_bitwidth
                    ).flatten()
                    w_blk[:, i:].addr_(err, H_inv_cho_blk[i, i:], alpha=-1)
                    errs[:, i] = err
                w[:, c2:].addmm_(errs, H_inv_cho[c1:c2, c2:], alpha=-1)
        else:
            qweight = torch.empty(d_row, d_col, device=device, dtype=torch.uint8)
            scale = torch.empty(d_row, num_groups, device=device, dtype=dtype)
            zero = torch.empty(d_row, num_groups, device=device, dtype=dtype)

        if dist_utils.is_dist_available_and_initialized():
            dist.barrier()
            dist.broadcast(qweight, src=0)
            dist.broadcast(scale, src=0)
            dist.broadcast(zero, src=0)

        return qweight, scale, zero, perm

    @torch.no_grad()
    def _find_params(self, w_cols: Tensor, cols: slice) -> None:
        """Fit shared scale and zero for one column group."""
        if not self.scale_search:
            self.quantizer.find_params(w_cols, weight=True)
            return
        self.quantizer.find_params_sliced(
            w_cols,
            self.bitwidth_options,
            self.bitwidth_weights,
            self.hessian_diag[cols],
            grid=self.scale_search_grid,
            zero_grid=self.scale_search_zero_grid,
            normalize=self.scale_search_normalize,
            maxshrink=self.scale_search_maxshrink,
        )

    def quantize(self) -> Tensor:
        self.quantization_pre_step()
        return self.step()

    @torch.no_grad()
    def _prepare(self):
        w = self.W
        zero_cols = torch.nonzero(w.eq(0).all(dim=0))
        H = self.H
        H[zero_cols, :] = 0
        H[:, zero_cols] = 0
        H[zero_cols, zero_cols] = 1
        H = linalg_utils.inv_sym(H)
        H_inv_cho = torch.linalg.cholesky(H, upper=True)
        return w, H_inv_cho
