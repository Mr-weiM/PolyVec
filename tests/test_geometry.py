import torch
from polyvec.geometry import chamfer_dist


def test_chamfer_identical_square_is_zero():
    square = torch.tensor(
        [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]
    )
    assert torch.isclose(chamfer_dist(square, square), torch.tensor(0.0))


def test_chamfer_translated_square_is_two():
    square = torch.tensor(
        [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]
    )
    shifted = square + torch.tensor([1.0, 0.0])
    assert torch.isclose(chamfer_dist(square, shifted), torch.tensor(2.0))
