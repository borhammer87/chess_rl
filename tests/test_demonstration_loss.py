import pytest
import torch

from chess_rl.training.demonstration_loss import demonstration_preference_loss


@pytest.mark.parametrize("values", [[0., 2., -1.], [3., 1., -1.], [2., 1., -1.]])
def test_single_positive_matches_conventional_dqfd(values):
    q = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([True, False, False])
    expected = (q + (~mask).to(q.dtype)).max() - q[0]
    torch.testing.assert_close(demonstration_preference_loss(q, mask, 1.), expected)


@pytest.mark.parametrize("values,mask,expected,gradient", [
    ([0., 2., -1.], [True, False, False], 3., [-1., 1., 0.]),
    ([3., 1.], [True, False], 0., [0., 0.]),
    ([2., 1.], [True, False], 0., [0., 0.]),
    ([2., 2., 1., 1.], [True, True, False, False], 0., [0., 0., 0., 0.]),
    ([0., 2., 3.], [True, True, False], 2., [0., -1., 1.]),
    # Another accepted action, rather than the recorded action at index 0, wins.
    ([0., 4., 2.], [True, True, False], 0., [0., 0., 0.]),
    ([2., 2., 3., 3.], [True, True, False, False], 2., [-.5, -.5, .5, .5]),
    ([2., 2., -1.], [True, True, True], 0., [0., 0., 0.]),
    ([-3.], [True], 0., [0.]),
    ([-3., -2., -5.], [True, False, False], 2., [-1., 1., 0.]),
])
def test_values_and_gradients(values, mask, expected, gradient):
    q = torch.tensor(values, requires_grad=True)
    accepted = torch.tensor(mask)
    loss = demonstration_preference_loss(q, accepted, 1.)
    assert loss.ndim == 0
    assert loss.item() == expected
    loss.backward()
    torch.testing.assert_close(q.grad, torch.tensor(gradient))
    torch.testing.assert_close(q, torch.tensor(values))
    assert accepted.tolist() == mask


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("mask", [[True, False], [True, True]])
def test_dtype_device_and_autograd_preserved(device, dtype, mask):
    q = torch.tensor([0., 2.], device=device, dtype=dtype, requires_grad=True)
    loss = demonstration_preference_loss(q, torch.tensor(mask, device=device), .5)
    assert loss.dtype == dtype and loss.device == q.device
    loss.backward()
    assert q.grad.dtype == dtype and q.grad.device == q.device
    expected = [0., 0.] if all(mask) else [-1., 1.]
    torch.testing.assert_close(q.grad, q.new_tensor(expected))


def test_nonleaf_noncontiguous_input_keeps_upstream_gradients():
    base = torch.tensor([0., 99., 1., 99.], dtype=torch.float64, requires_grad=True)
    q = (base * 2)[::2]
    loss = demonstration_preference_loss(q, torch.tensor([True, False]), .5)
    loss.backward()
    torch.testing.assert_close(base.grad, base.new_tensor([-2., 0., 2., 0.]))


def test_gradcheck_away_from_ties():
    q = torch.tensor([.1, 1., -.5], dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([True, False, True])
    assert torch.autograd.gradcheck(lambda x: demonstration_preference_loss(x, mask, .5), (q,))


@pytest.mark.parametrize("q,mask,error", [
    ([1.], torch.tensor([True]), TypeError),
    (torch.tensor([1.]), [True], TypeError),
    (torch.tensor([1]), torch.tensor([True]), TypeError),
    (torch.tensor([1j]), torch.tensor([True]), TypeError),
    (torch.tensor([True]), torch.tensor([True]), TypeError),
    (torch.tensor([1.]), torch.tensor([1]), TypeError),
    (torch.tensor([1.]), torch.tensor([1.]), TypeError),
    (torch.tensor([]), torch.tensor([], dtype=torch.bool), ValueError),
    (torch.tensor(1.), torch.tensor(True), ValueError),
    (torch.ones(1, 2), torch.ones(1, 2, dtype=torch.bool), ValueError),
    (torch.ones(2), torch.tensor([True]), ValueError),
    (torch.ones(2), torch.tensor([[True, False]]), ValueError),
    (torch.ones(2), torch.tensor([False, False]), ValueError),
    (torch.tensor([float("nan")]), torch.tensor([True]), ValueError),
    (torch.tensor([float("inf")]), torch.tensor([True]), ValueError),
    (torch.tensor([-float("inf")]), torch.tensor([True]), ValueError),
    (torch.ones(2).to_sparse(), torch.tensor([True, False]), ValueError),
    (torch.ones(2), torch.tensor([True, False]).to_sparse(), ValueError),
])
def test_invalid_tensors(q, mask, error):
    with pytest.raises(error):
        demonstration_preference_loss(q, mask, .5)


@pytest.mark.parametrize("margin", [0., -1., float("nan"), float("inf"), -float("inf")])
def test_invalid_margin_values(margin):
    with pytest.raises(ValueError, match="margin"):
        demonstration_preference_loss(torch.ones(2), torch.tensor([True, False]), margin)


@pytest.mark.parametrize("margin", [True, None, "1", 1j, torch.tensor(1.), [1.]])
def test_invalid_margin_types(margin):
    with pytest.raises(TypeError, match="margin"):
        demonstration_preference_loss(torch.ones(2), torch.tensor([True, False]), margin)


@pytest.mark.parametrize("margin", [1e-100, 1e100])
def test_margin_must_remain_positive_finite_in_q_dtype(margin):
    with pytest.raises(ValueError, match="Q dtype"):
        demonstration_preference_loss(torch.ones(2), torch.tensor([True, False]), margin)


def test_device_mismatch_rejected_before_computation():
    with pytest.raises(ValueError, match="same device"):
        demonstration_preference_loss(torch.ones(2), torch.ones(2, dtype=torch.bool, device="meta"), 1.)
