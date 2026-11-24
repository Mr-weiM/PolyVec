"""Standard Mask2Former loss terms used by the building baseline.

Follows mmdet's Mask2Former loss composition (Apache-2.0); implemented as pure
functions for release and testing.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def classification_ce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int = 1,
    weight: float = 2.0,
) -> torch.Tensor:
    """Cross-entropy with a no-object class, scaled by ``weight``."""
    return F.cross_entropy(logits, labels) * weight


def mask_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weight: float = 5.0,
) -> torch.Tensor:
    """Binary cross-entropy with logits, scaled by ``weight``."""
    return F.binary_cross_entropy_with_logits(logits, targets) * weight


def mask_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weight: float = 5.0,
    eps: float = 1.0,
) -> torch.Tensor:
    """Naive Dice loss on sigmoid probabilities, scaled by ``weight``."""
    probs = torch.sigmoid(logits)
    num = 2.0 * (probs * targets).sum()
    den = probs.sum() + targets.sum() + eps
    return weight * (1.0 - num / den)
