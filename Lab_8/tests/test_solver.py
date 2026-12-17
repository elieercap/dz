import numpy as np
from numpy.testing import assert_allclose

from main import ALPHA, f
from src.analysis import solve_sparse, residual_metrics
from src.matrices import build_rhs, build_sparse_matrix


def test_manufactured_solution():
    matrix = build_sparse_matrix(6, ALPHA)
    exact = np.arange(1, 7, dtype=float)
    solution = solve_sparse(matrix, matrix @ exact)
    assert_allclose(solution, exact, rtol=1e-10, atol=1e-12)


def test_residual_is_small():
    matrix = build_sparse_matrix(12, ALPHA)
    _, rhs = build_rhs(12, f)
    solution = solve_sparse(matrix, rhs)
    absolute, _ = residual_metrics(matrix, solution, rhs)
    assert absolute < 1e-11


def test_variant_function():
    values = f(np.array([0, 0.5]))
    assert_allclose(values, [0.5, 1.5], rtol=1e-10, atol=1e-12)
