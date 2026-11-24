import torch
from polyvec.tokenizer import resample_ring


def test_resample_square_to_eight_points():
    square = torch.tensor(
        [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [0.0, 0.0]]
    )
    out = resample_ring(square, 8)
    expected = torch.tensor(
        [[0.0, 0.0], [2.0, 0.0], [4.0, 0.0], [4.0, 2.0],
         [4.0, 4.0], [2.0, 4.0], [0.0, 4.0], [0.0, 2.0]]
    )
    assert out.shape == (8, 2)
    assert torch.allclose(out, expected, atol=1e-5)


def test_resample_degenerate_ring_repeats_first_point():
    ring = torch.tensor([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
    out = resample_ring(ring, 4)
    assert out.shape == (4, 2)
    assert torch.allclose(out, torch.full((4, 2), 1.0))


def test_resample_one_point_ring_repeats_point():
    ring = torch.tensor([[1.0, 1.0]])
    out = resample_ring(ring, 4)
    assert out.shape == (4, 2)
    assert torch.allclose(out, torch.full((4, 2), 1.0))
