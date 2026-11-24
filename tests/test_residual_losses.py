import torch
from polyvec.losses.residual import (
    chamfer_loss,
    polyvec_loss,
    residual_smooth_l1,
    vertex_boundary_loss,
)


def test_residual_smooth_l1_zero_and_known():
    z = torch.zeros(1, 2, 2)
    assert torch.isclose(residual_smooth_l1(z, z), torch.tensor(0.0))
    one = torch.ones(1, 2, 2)
    # beta=1 时 SmoothL1(0, 1) = 0.5。
    assert torch.isclose(residual_smooth_l1(z, one), torch.tensor(0.5))


def test_vertex_boundary_loss_is_zero_on_boundary():
    gt = torch.tensor(
        [[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]]]
    )
    pred = gt[:, :4]
    loss = vertex_boundary_loss(pred, gt, torch.tensor([4]))
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-5)


def test_vertex_boundary_loss_one_pixel_inside_is_one():
    gt = torch.tensor(
        [[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]]]
    )
    pred = torch.tensor([[[1.0, 1.0], [9.0, 1.0], [9.0, 9.0], [1.0, 9.0]]])
    loss = vertex_boundary_loss(pred, gt, torch.tensor([4]))
    assert torch.isclose(loss, torch.tensor(1.0), atol=0.05)


def test_vertex_boundary_loss_empty_is_zero():
    loss = vertex_boundary_loss(
        torch.zeros(1, 0, 2), torch.zeros(1, 0, 2), torch.tensor([0])
    )
    assert torch.isclose(loss, torch.tensor(0.0))


def test_chamfer_identical_is_zero_and_empty_is_zero():
    gt = torch.tensor(
        [[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]]
    )
    assert torch.isclose(chamfer_loss(gt, gt, torch.tensor([4])), torch.tensor(0.0))
    assert torch.isclose(
        chamfer_loss(torch.zeros(1, 0, 2), torch.zeros(1, 0, 2), torch.tensor([0])),
        torch.tensor(0.0),
    )


def test_nonfinite_prediction_returns_finite_loss():
    gt = torch.tensor(
        [[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]]]
    )
    pred = torch.tensor([[[float("nan"), 0.0], [10.0, 0.0],
                          [10.0, 10.0], [0.0, 10.0]]])
    loss = vertex_boundary_loss(pred, gt, torch.tensor([4]))
    assert torch.isfinite(loss)


def test_polyvec_loss_returns_keys_and_weighted_total():
    delta = torch.zeros(1, 4, 2)
    target = torch.zeros(1, 4, 2)
    gt = torch.tensor(
        [[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]]]
    )
    pred = gt[:, :4]
    out = polyvec_loss(delta, target, pred, gt, torch.tensor([4]))
    assert set(out) == {"delta_res", "vertex", "chamfer", "total"}
    assert torch.isclose(out["total"], out["delta_res"] + out["vertex"])


def test_gradients_flow():
    delta = torch.zeros(1, 4, 2, requires_grad=True)
    target = torch.ones(1, 4, 2)
    gt = torch.tensor(
        [[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]]]
    )
    pred = gt[:, :4].clone().requires_grad_(True)
    out = polyvec_loss(delta, target, pred, gt, torch.tensor([4]))
    out["total"].backward()
    assert delta.grad is not None
    assert pred.grad is not None


def test_chamfer_empty_prediction_with_gt_is_zero():
    gt = torch.tensor(
        [[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]]
    )
    loss = chamfer_loss(torch.zeros(1, 0, 2), gt, torch.tensor([4]))
    assert torch.isclose(loss, torch.tensor(0.0))
