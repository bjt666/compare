"""Pixel classification losses shared by the comparison models."""

import torch
from torch.nn import functional as F

from .dataset import IGNORE_LABEL


def pixel_cross_entropy(logits: torch.Tensor, labels: torch.Tensor, **kwargs) -> torch.Tensor:
    """Average cross-entropy over annotated pixels, with zero for an empty mask."""
    loss = F.cross_entropy(logits, labels, ignore_index=IGNORE_LABEL, **kwargs)
    return torch.where((labels != IGNORE_LABEL).any(), loss, 0.0)
