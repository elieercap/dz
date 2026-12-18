"""2.4. Два варианта из файла 2-4. Уравнение -k u'' + r u = f на [0, 1]."""
import numpy as np
from mpi4py import MPI
from dolfinx import mesh, fem
import ufl

N = 5
h = 1.0 / N
x_nodes = np.linspace(0.0, 1.0, N + 1)
domain = mesh.create_unit_interval(MPI.COMM_SELF, N)
V = fem.functionspace(domain, ("Lagrange", 1))
u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
perm = np.argsort(V.tabulate_dof_coordinates()[:, 0])


def solve(k, r):
    # Матрица из предыдущего задания до учёта граничных условий.
    A0 = np.zeros((N + 1, N + 1))
    for i in range(N):
        j = i + 1
        A0[i, i] += k / h + r * h / 3
        A0[i, j] += -k / h + r * h / 6
        A0[j, i] += -k / h + r * h / 6
        A0[j, j] += k / h + r * h / 3

    a = fem.form((k * ufl.inner(ufl.grad(u), ufl.grad(v)) + r * u * v) * ufl.dx)

    # Во втором варианте справа нулевой поток, поэтому добавки к bb нет.
    variants = [(6.0, [(0, 1.0), (N, 0.0)]), (3.0, [(0, 5.0)])]
    for number, (f, conditions) in enumerate(variants, 1):
        AA = A0.copy()
        bb = np.zeros(N + 1)
        for i in range(N):
            bb[i] += f * h / 2
            bb[i + 1] += f * h / 2

        for i, g in conditions:
            bb -= AA[:, i] * g
            AA[i, :] = 0.0
            AA[:, i] = 0.0
            AA[i, i] = 1.0
            bb[i] = g
        u_manual = np.linalg.solve(AA, bb)

        ff = fem.Constant(domain, f)
        L = fem.form(ff * v * ufl.dx)
        bcs = []
        for i, g in conditions:
            dofs = fem.locate_dofs_geometrical(V, lambda x: np.isclose(x[0], x_nodes[i]))
            bcs.append(fem.dirichletbc(np.float64(g), dofs, V))

        A = fem.assemble_matrix(a, bcs=bcs)
        b = fem.assemble_vector(L)
        fem.apply_lifting(b.array, [a], [bcs])
        fem.set_bc(b.array, bcs)
        u_fem = np.linalg.solve(A.to_dense(), b.array)[perm]

        print(f"\nВариант {number}, k = {k}, r = {r}, f = {f}")
        print("Координаты:", x_nodes)
        print("Ручное решение:", u_manual)
        print("Решение DOLFINx:", u_fem)
        print("Макс. разница:", np.max(np.abs(u_manual - u_fem)))
        np.testing.assert_allclose(u_manual, u_fem, atol=1e-12, rtol=1e-12)


np.set_printoptions(precision=6, suppress=True)
solve(k=80, r=0)
solve(k=7, r=0.1)
