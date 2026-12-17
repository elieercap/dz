import numpy as np
from scipy.sparse import diags_array


def build_rhs(n, f):
    if n < 1:
        raise ValueError("N должно быть положительным")
    x = np.arange(1, n + 1) / (n + 1)
    b = np.asarray(f(x), dtype=float)
    if b.shape != (n,) or not np.isfinite(b).all():
        raise ValueError("Нужен вектор из N конечных чисел")
    return x, b


def check_parameters(n, alpha):
    if n < 1 or alpha <= 0 or not np.isfinite(alpha):
        raise ValueError("Требуется N >= 1 и alpha > 0")


def build_dense_matrix(n, alpha):
    check_parameters(n, alpha)
    side = np.ones(n - 1)
    return (2 + alpha) * np.eye(n) - np.diag(side, 1) - np.diag(side, -1)


def build_sparse_matrix(n, alpha):
    check_parameters(n, alpha)
    return diags_array([-1, 2 + alpha, -1], offsets=[-1, 0, 1],
                       shape=(n, n), dtype=float, format="csr")
