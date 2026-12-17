import pytest
from numpy.testing import assert_allclose

from main import ALPHA
from src.matrices import build_dense_matrix, build_sparse_matrix


def test_matrix_structure():
    expected = [[2.25, -1, 0],
                [-1, 2.25, -1],
                [0, -1, 2.25]]
    dense = build_dense_matrix(3, ALPHA)
    sparse = build_sparse_matrix(3, ALPHA)
    assert dense.shape == sparse.shape == (3, 3)
    assert_allclose(dense, expected, rtol=1e-10, atol=1e-12)
    assert_allclose(sparse.toarray(), expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("n", [1, 2, 5, 10, 6, 12])
def test_sparse_nnz(n):
    matrix = build_sparse_matrix(n, ALPHA)
    assert matrix.nnz == 3 * n - 2
