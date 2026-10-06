from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.distributed as dist
from torch import Tensor
from torch.nn.modules.conv import _ConvNd

from src import dist_utils
from src import model_utils
from src import linalg_utils as linalg_utils
from src.quant_utils_gptq import Quantizer


torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


class GPTQ:

    def __init__(
        self,
        layer: nn.Module,
        bitwidth: int,
        perchannel: bool = True,
        group_size: Optional[int] = None,
        sym: bool = False,
        mse: bool = False,
        mse_grid: int = 100,
        mse_maxshrink: float = 0.8,
        mse_norm: float = 2.0,
        rel_damp: float = 1e-2,
        block_size: int = None,
        act_order: bool = False,
        verbose: bool = False,
    ):
        self._validate_layer(layer)
        self.layer = layer
        self.W = self.layer.weight
        self.d_row, self.d_col = model_utils.get_number_of_rows_and_cols(layer)
        self.bitwidth = bitwidth
        self.quantizer = Quantizer()
        self.quantizer.configure(
            bits=self.bitwidth,
            perchannel=perchannel,
            sym=sym,
            mse=mse,
            grid=mse_grid,
            maxshrink=mse_maxshrink,
            norm=mse_norm,
        )
        self.rel_damp = rel_damp
        self.block_size = block_size or self.d_col
        self.act_order = act_order
        self.group_size = group_size
        self.W_device = self.W.device
        self.W_dtype = self.W.dtype
        self.W_shape = self.W.shape
        self.H = None
        self.num_samples = 0
        self.verbose = verbose

        self.times = []

    @staticmethod
    def _validate_layer(layer):
        assert isinstance(layer, (nn.Linear, _ConvNd)), "OBC supports only linear and convolutional layers."

    @torch.no_grad()
    def update(self, input: Tensor) -> None:
        """Update the Hessian estimate from layer inputs."""
        batch_size = input.shape[0]
        if self.H is None:
            self.H = torch.zeros((self.d_col, self.d_col), device=input.device, dtype=torch.float32)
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
        self.num_samples = 0
        torch.cuda.empty_cache()

    @torch.no_grad()
    def quantization_pre_step(self) -> None:
        """Regularize the Hessian and reshape weights."""
        assert self.H is not None, "One has to process at least one sample of calibration data to run pruning"
        if dist_utils.is_dist_available_and_initialized():
            dist.all_reduce(self.H, op=dist.ReduceOp.AVG)
        pruned_ids = torch.diag(self.H) == 0
        self.H[pruned_ids, pruned_ids] = 1
        damp = self.rel_damp * torch.diag(self.H).mean()
        self.H[range(self.d_col), range(self.d_col)] += damp
        self.W = self.W.clone().float()
        if isinstance(self.layer, _ConvNd):
            self.W = self.W.flatten(1, -1)
        self.W[:, pruned_ids] = 0
        self.pre_step_completed = True

    @torch.no_grad()
    def step(self) -> Tuple[dict, dict, dict, Optional[Tensor]]:
        d_row, d_col, block_size, device, dtype = self.d_row, self.d_col, self.block_size, self.W_device, self.W_dtype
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

        if dist_utils.is_main():
            w_all, H_inv_cho_all = self._prepare()

            w = w_all.clone()
            H_inv_cho = H_inv_cho_all.clone()
            if not self.quantizer.ready():
                self.quantizer.find_params(w, weight=True)

            if not self.group_size:
                # Save ungrouped parameters here; the loop never refits them.
                scale[:, 0] = self.quantizer.scale.flatten().to(dtype)
                zero[:, 0] = self.quantizer.zero.flatten().to(zero.dtype)

            for c1 in range(0, d_col, block_size):
                    c2 = min(c1 + block_size, d_col)
                    ncols = c2 - c1
                    w_blk = w[:, c1:c2].clone()
                    errs = torch.zeros_like(w_blk)
                    losses_blk = torch.zeros_like(w_blk)
                    H_inv_cho_blk = H_inv_cho[c1:c2, c1:c2]
                    for i in range(ncols):
                        w_ci = w_blk[:, i]
                        d = H_inv_cho_blk[i, i]

                        if self.group_size and (c1 + i) % group_size == 0:
                            self.quantizer.find_params(w[:, (c1 + i) : (c1 + i + group_size)], weight=True)
                            scale[:, (c1 + i) // group_size] = self.quantizer.scale.flatten()
                            zero[:, (c1 + i) // group_size] = self.quantizer.zero.flatten()

                        q = self.quantizer.quantize(w_ci.unsqueeze(1))
                        w_q = self.quantizer.dequantize(q).flatten()
                        qweight[:, c1 + i] = q.flatten()
                        err = (w_ci - w_q) / d
                        losses_blk[:, i] = err**2

                        w[:, c1 + i] = w_q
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
