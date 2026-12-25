"""2.6. Два варианта из файла 2-6. Уравнение -div(k grad u) + r u = f."""
import numpy as np
from mpi4py import MPI
from dolfinx import mesh, fem
import ufl

N = 4
domain = mesh.create_unit_square(MPI.COMM_SELF, N, N, mesh.CellType.triangle)
V = fem.functionspace(domain, ("Lagrange", 1))
u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
xy = V.tabulate_dof_coordinates()[:, :2]
n = len(xy)
num_cells = domain.topology.index_map(2).size_local
# В выводе строки идут по возрастанию y, столбцы по возрастанию x.
# Округление устраняет погрешности координат в одной строке.
perm = np.lexsort((xy[:, 0], np.round(xy[:, 1], 12)))

def gamma1(x):
    # Во втором варианте Γ1 — левая и правая стороны.
    return np.isclose(x[0], 0) | np.isclose(x[0], 1)

def boundary(x):
    return gamma1(x) | np.isclose(x[1], 0) | np.isclose(x[1], 1)

# На Γ2 (низ и верх) во втором варианте поток равен нулю.
variants = [(1.0, 0.1, 1.0, boundary), (0.3, 0.0, 1.0, gamma1)]
for number, (k, r, f, marker) in enumerate(variants, 1):
    AA = np.zeros((n, n))
    bb = np.zeros(n)
    for ci in range(num_cells):
        dofs = V.dofmap.cell_dofs(ci)
        x1, y1 = xy[dofs[0]]
        x2, y2 = xy[dofs[1]]
        x3, y3 = xy[dofs[2]]

        S = abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)) / 2
        # Разности координат для вычисления градиентов базисных функций.
        b = [y2 - y3, y3 - y1, y1 - y2]
        c = [x3 - x2, x1 - x3, x2 - x1]

        for i in range(3):
            for j in range(3):
                K = k * (b[i] * b[j] + c[i] * c[j]) / (4 * S)
                if i == j:
                    M = r * S / 6
                else:
                    M = r * S / 12
                AA[dofs[i], dofs[j]] += K + M

            bb[dofs[i]] += f * S / 3

    # Оба варианта имеют однородное условие Дирихле на выбранной границе.
    for i in np.flatnonzero(marker(xy.T)):
        AA[i, :] = 0.0
        AA[:, i] = 0.0
        AA[i, i] = 1.0
        bb[i] = 0.0
    u_manual = np.linalg.solve(AA, bb)

    kk = fem.Constant(domain, k)
    rr = fem.Constant(domain, r)
    ff = fem.Constant(domain, f)
    a = fem.form((ufl.inner(kk * ufl.grad(u), ufl.grad(v)) + rr * u * v) * ufl.dx)
    L = fem.form(ff * v * ufl.dx)
    fixed = fem.locate_dofs_geometrical(V, marker)
    bcs = [fem.dirichletbc(np.float64(0.0), fixed, V)]
    A = fem.assemble_matrix(a, bcs=bcs)
    b_fem = fem.assemble_vector(L)
    fem.apply_lifting(b_fem.array, [a], [bcs])
    fem.set_bc(b_fem.array, bcs)
    u_fem = np.linalg.solve(A.to_dense(), b_fem.array)

    print(f"\nВариант {number}, k = {k}, r = {r}, f = {f}")
    print("Столбцы x и строки y:", np.linspace(0, 1, N + 1))
    print("Ручное решение:")
    print(u_manual[perm].reshape(N + 1, N + 1))
    print("Решение DOLFINx:")
    print(u_fem[perm].reshape(N + 1, N + 1))
    print("Макс. разница:", np.max(np.abs(u_manual - u_fem)))
    np.testing.assert_allclose(u_manual, u_fem, atol=1e-12, rtol=1e-12)
