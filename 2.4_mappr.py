"""2.4. Два варианта из файла 2-4. Уравнение -k u'' = f на [0, 1]."""
import numpy as np
from mpi4py import MPI
from dolfinx import mesh, fem
import ufl

N = 5
k = 80.0
x_nodes = np.linspace(0.0, 1.0, N + 1)
domain = mesh.create_unit_interval(MPI.COMM_SELF, N)
V = fem.functionspace(domain, ("Lagrange", 1))
u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
kk = fem.Constant(domain, k)
a = fem.form(ufl.inner(kk * ufl.grad(u), ufl.grad(v)) * ufl.dx)
perm = np.argsort(V.tabulate_dof_coordinates()[:, 0])

# Для второго варианта справа нулевой поток. Вклад в правую часть равен нулю.
variants = [(6.0, [(0, 1.0), (N, 0.0)]), (3.0, [(0, 5.0)])]
for number, (f, conditions) in enumerate(variants, 1):
    AA = np.zeros((N + 1, N + 1))
    bb = np.zeros(N + 1)
    for ci in range(N):
        i, j = ci, ci + 1
        h = x_nodes[j] - x_nodes[i]
        AA[i, i] += k / h
        AA[i, j] -= k / h
        AA[j, i] -= k / h
        AA[j, j] += k / h
        bb[i] += f * h / 2
        bb[j] += f * h / 2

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

    print(f"\nВариант {number}, k = {k}, f = {f}")
    print("Координаты:", x_nodes)
    print("Ручное решение:", u_manual)
    print("Решение DOLFINx:", u_fem)
    print("Макс. разница:", np.max(np.abs(u_manual - u_fem)))
    np.testing.assert_allclose(u_manual, u_fem, atol=1e-12, rtol=1e-12)
