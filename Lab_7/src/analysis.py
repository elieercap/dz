from statistics import median
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import spsolve

from .matrices import build_rhs, build_dense_matrix, build_sparse_matrix


def solve_dense(matrix, rhs):
    return np.linalg.solve(matrix, rhs)


def solve_sparse(matrix, rhs):
    return spsolve(matrix, rhs)


def residual_metrics(matrix, solution, rhs):
    absolute = np.linalg.norm(matrix @ solution - rhs)
    norm = np.linalg.norm(rhs)
    return absolute, absolute / norm if norm else None


def dense_memory_bytes(n):
    return 8 * n ** 2


def csr_memory_bytes(matrix):
    return matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes


def measure(func, *args):
    times = []
    for _ in range(5):
        start = perf_counter()
        result = func(*args)
        times.append(perf_counter() - start)
    return result, median(times)


def benchmark_variant(alpha, f, sizes):
    rows = []
    for n in sizes:
        _, b = build_rhs(n, f)
        csr, build_time = measure(build_sparse_matrix, n, alpha)
        u, solve_time = measure(solve_sparse, csr, b)
        assert csr.shape == (n, n) and csr.nnz == 3 * n - 2
        assert csr.dtype == np.float64 and csr.format == "csr"
        absolute, relative = residual_metrics(csr, u, b)
        rows.append(dict(N=n, nnz=csr.nnz, matrix="CSR", method="spsolve",
                         abs_res=absolute, rel_res=relative, build_s=build_time,
                         solve_s=solve_time, bytes_used=csr_memory_bytes(csr),
                         dense_bytes=dense_memory_bytes(n)))

        if n <= 320:
            dense, build_time = measure(build_dense_matrix, n, alpha)
            v, solve_time = measure(solve_dense, dense, b)
            np.testing.assert_array_equal(dense, csr.toarray())
            np.testing.assert_allclose(v, u, rtol=1e-10, atol=1e-12)
            absolute, relative = residual_metrics(dense, v, b)
            rows.append(dict(N=n, nnz=np.count_nonzero(dense), matrix="NumPy",
                             method="solve", abs_res=absolute, rel_res=relative,
                             build_s=build_time, solve_s=solve_time,
                             bytes_used=dense.nbytes, dense_bytes=dense_memory_bytes(n)))
    return rows
