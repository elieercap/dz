import numpy as np
from scipy.linalg import eig

max_iter=10000
delta=1e-8
eps=1e-10

def pm_algorithm(A, y0=None):
    A = np.asarray(A)
    n = A.shape[0]
    if y0 is None:
        y0 = np.ones(n)
    else:
        y0 = np.asarray(y0, dtype=float)
    x_prev = y / np.linalg.norm(y)
    lam_prev = None
    for k in range(1, max_iter + 1):
        y = A @ x_prev
        x = y / np.linalg.norm(y)
        mask = np.abs(x_prev) > delta
        lam_i = y[mask] / x_prev[mask]
        lam = lam_i.mean()
        if lam_prev is not None:
            cis = abs(lam - lam_prev) < eps
            ea = np.all(np.abs(lam_i - lam) < 1e-6)

            if cis and ea:
                return lam, x, k
        lam_prev = lam
        x_prev = x
    return lam, x, max_iter

def sp_algorithm(A, y0=None):
    A = np.asarray(A)
    n = A.shape[0]
    if y0 is None:
        y0 = np.ones(n)
    else:
        y0 = np.asarray(y0)
    lam_prev = 0.0
    s0 = y0 @ y0
    x_prev = y0 / np.sqrt(s0)
    for k in range(1, max_iter + 1):
        y = A @ x_prev
        s = y @ y
        t = y @ x_prev
        x = y / np.sqrt(s)
        lam = s / t
        if abs(lam - lam_prev) <= eps:
            return lam, x, k
        lam_prev = lam
        x_prev = x
    return lam, x, max_iter

def solve(A, method):
    if method == "PM":
        lam, x, k = pm_algorithm(A)
    else:
        lam, x, k = sp_algorithm(A)
    w, v = eig(A)
    i = np.argmax(np.abs(w))
    lam_sc = w[i].real
    x_sc = v[:, i].real
    x_sc = x_sc / np.linalg.norm(x_sc)
    if x @ x_sc < 0:
        x_sc = -x_sc
    print("Итераций:", k)
    print(f"{method}:    lambda =", round(lam, 10), " x =", x)
    print("scipy: lambda =", round(lam_sc, 10), " x =", x_sc)
    print("Разность lambda:", abs(lam - lam_sc))
    print("Норма разности векторов:", np.linalg.norm(x - x_sc))
    print()


A_a = np.array([[8, 1, 3],
                [2, 10, 0],
                [1, 1, 12]])

A_b = np.array([[10, 0, 2, 5, 0],
                [2, 1, 0, 4, 0],
                [3, 0, 4, 1, 0],
                [0, 2, 4, 2, 0],
                [3, 0, 0, 1, 1]])

A_2 = np.array([[16, 2, 3, 4],
              [2, 16, 3, 4],
              [3, 3, 16, 2],
              [4, 4, 2, 16]])

print("1_a")
solve(A_a, "PM")
print("1_b")
solve(A_b, "PM")
print("2")
solve(A_2, "SP")
