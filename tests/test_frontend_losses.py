import math
import torch
from frontend.losses import classification_ce_loss, mask_ce_loss, mask_dice_loss


def test_classification_ce_uniform_logits():
    logits = torch.zeros(1, 2)
    labels = torch.tensor([0])
    assert torch.isclose(
        classification_ce_loss(logits, labels, weight=1.0),
        torch.tensor(math.log(2.0)),
        atol=1e-6,
    )


def test_classification_ce_default_weight_doubles():
    logits = torch.zeros(1, 2)
    labels = torch.tensor([0])
    assert torch.isclose(
        classification_ce_loss(logits, labels),
        torch.tensor(2.0 * math.log(2.0)),
        atol=1e-6,
    )


def test_classification_ce_confident_correct_is_small():
    logits = torch.tensor([[10.0, -10.0]])
    labels = torch.tensor([0])
    assert classification_ce_loss(logits, labels) < 1e-4


def test_mask_ce_uniform_logits():
    logits = torch.zeros(1, 2, 2)
    targets = torch.zeros(1, 2, 2)
    assert torch.isclose(
        mask_ce_loss(logits, targets, weight=1.0),
        torch.tensor(math.log(2.0)),
        atol=1e-6,
    )


def test_mask_ce_default_weight_scales():
    logits = torch.zeros(1, 2, 2)
    targets = torch.zeros(1, 2, 2)
    assert torch.isclose(
        mask_ce_loss(logits, targets),
        torch.tensor(5.0 * math.log(2.0)),
        atol=1e-6,
    )


def test_dice_loss_perfect_is_small():
    logits = torch.tensor([[[10.0, -10.0]]])
    targets = torch.tensor([[[1.0, 0.0]]])
    assert mask_dice_loss(logits, targets, weight=1.0, eps=0.0) < 1e-3


def test_dice_loss_half_prob_without_eps_is_one_third():
    logits = torch.zeros(1, 1, 1)
    targets = torch.ones(1, 1, 1)
    assert torch.isclose(
        mask_dice_loss(logits, targets, weight=1.0, eps=0.0),
        torch.tensor(1.0 / 3.0),
        atol=1e-6,
    )


def test_dice_loss_default_eps_is_point_six():
    logits = torch.zeros(1, 1, 1)
    targets = torch.ones(1, 1, 1)
    assert torch.isclose(
        mask_dice_loss(logits, targets, weight=1.0),
        torch.tensor(0.6),
        atol=1e-6,
    )
