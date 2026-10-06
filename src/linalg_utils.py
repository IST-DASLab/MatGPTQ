import torch
from torch import Tensor


__all__ = ["inv_sym"]


def inv_sym(X: Tensor):
    """Invert a symmetric positive definite matrix via Cholesky."""
    return torch.cholesky_inverse(torch.linalg.cholesky(X))
