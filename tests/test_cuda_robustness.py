"""GPU: bad arguments are rejected before a kernel runs; sampling stays on possible outcomes."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

X = np.array([[0, 1], [1, 0]], dtype=complex)


def _backend(n: int) -> Any:
    from qsimgpu.backends.cuda_backend import CudaBackend
    return CudaBackend(n)


@pytest.mark.parametrize("target, controls", [(5, ()), (-1, ()), (0, (0,)), (0, (1, 1)), (0, (9,))])
def test_apply_1q_matrix_rejects_bad_arguments_and_leaves_the_state_alone(
        target: int, controls: tuple[int, ...]) -> None:
    b = _backend(3)
    before = b.statevector().copy()
    with pytest.raises(ValueError):
        b.apply_1q_matrix(X, target, controls)
    np.testing.assert_array_equal(b.statevector(), before)


def test_apply_1q_matrix_rejects_a_wrong_shape() -> None:
    with pytest.raises(ValueError, match="shape"):
        _backend(3).apply_1q_matrix(np.eye(4, dtype=complex), 0)


@pytest.mark.parametrize("targets, controls", [
    ((0, 5), ()), ((0, 0), ()), ((0, 1), (1,)), ((-2, 1), ()),
])
def test_apply_kq_matrix_rejects_bad_arguments(targets: tuple[int, ...],
                                                controls: tuple[int, ...]) -> None:
    b = _backend(3)
    with pytest.raises(ValueError):
        b.apply_kq_matrix(np.eye(4, dtype=complex), targets, controls)


def test_apply_kq_matrix_rejects_a_wrong_shape() -> None:
    with pytest.raises(ValueError, match="shape"):
        _backend(3).apply_kq_matrix(np.eye(2, dtype=complex), (0, 1))


def test_the_context_survives_a_rejected_call() -> None:
    b = _backend(3)
    with pytest.raises(ValueError):
        b.apply_1q_matrix(X, 40)
    b.apply_1q_matrix(X, 1)  # still works: nothing was written out of bounds
    assert b.probabilities()[2] == pytest.approx(1.0)


def test_sampling_never_returns_an_outcome_with_zero_probability(
        monkeypatch: pytest.MonkeyPatch) -> None:
    # |0...0> with several chunks: every chunk after the first has probability zero. A draw that
    # rounds up to the total must still land on an outcome that can happen.
    b = _backend(12)

    class Top:
        def __init__(self, *_: Any) -> None: ...
        def random(self, n: int) -> np.ndarray:
            return np.ones(n)

    monkeypatch.setattr(np.random, "default_rng", lambda *_a, **_k: Top())
    assert b.sample(20, seed=0) == {0: 20}
