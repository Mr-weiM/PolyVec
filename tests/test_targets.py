import torch
from polyvec.losses.targets import dense_residual_targets


def test_owner_points_get_vertex_residuals_and_others_zero():
    # 一个正方形；每个顶点都有唯一的最近轮廓点。
    verts = torch.tensor(
        [[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]]]
    )
    num = torch.tensor([4])
    contour = torch.tensor([[
        [1.0, 1.0], [5.0, 0.0], [9.0, 1.0], [10.0, 5.0],
        [9.0, 9.0], [5.0, 10.0], [1.0, 9.0], [0.0, 5.0],
    ]])
    out = dense_residual_targets(verts, num, contour, max_res_px=16.0)
    assert out.shape == (1, 8, 2)
    # 顶点 (0,0) 归属轮廓点 (1,1)：目标 (-1,-1)/16。
    assert torch.allclose(out[0, 0], torch.tensor([-1.0 / 16.0, -1.0 / 16.0]))
    # 顶点 (10,0) 归属 (9,1)：目标 (1,-1)/16。
    assert torch.allclose(out[0, 2], torch.tensor([1.0 / 16.0, -1.0 / 16.0]))
    # 非归属点保持 0。
    assert torch.allclose(out[0, 1], torch.zeros(2))


def test_zero_vertices_returns_zeros():
    verts = torch.zeros(1, 5, 2)
    num = torch.tensor([0])
    contour = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]])
    out = dense_residual_targets(verts, num, contour)
    assert torch.allclose(out, torch.zeros(1, 3, 2))


def test_single_vertex_is_finite():
    verts = torch.tensor([[[3.0, 3.0], [0.0, 0.0]]])
    num = torch.tensor([1])
    contour = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]])
    out = dense_residual_targets(verts, num, contour)
    assert torch.isfinite(out).all()


def test_nonfinite_contour_is_sanitized():
    verts = torch.tensor([[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]])
    num = torch.tensor([4])
    contour = torch.tensor([[
        [float("nan"), 0.0], [5.0, 0.0], [float("inf"), 10.0], [0.0, 5.0],
    ]])
    out = dense_residual_targets(verts, num, contour)
    assert torch.isfinite(out).all()


def test_empty_contour_returns_zeros():
    verts = torch.zeros(1, 5, 2)
    num = torch.tensor([4])
    contour = torch.zeros(1, 0, 2)
    out = dense_residual_targets(verts, num, contour)
    assert out.shape == (1, 0, 2)
