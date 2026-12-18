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
        points = xy[dofs]
        edges = points[1:] - points[0]
        area = abs(np.linalg.det(edges)) / 2

 # Столбцы обратной матрицы — коэффициенты функций a + b*x + c*y.
        B = np.column_stack((np.ones(3), points))
        gradients = np.linalg.inv(B)[1:, :].T
        K = k * area * (gradients @ gradients.T)
        M = r * area / 12 * (np.ones((3, 3)) + np.eye(3))
        AA[np.ix_(dofs, dofs)] += K + M
        bb[dofs] += f * area / 3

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
    b = fem.assemble_vector(L)
    fem.apply_lifting(b.array, [a], [bcs])
    fem.set_bc(b.array, bcs)
    u_fem = np.linalg.solve(A.to_dense(), b.array)

    print(f"\nВариант {number}, k = {k}, r = {r}, f = {f}")
    print("Столбцы x и строки y:", np.linspace(0, 1, N + 1))
    print("Ручное решение:")
    print(u_manual[perm].reshape(N + 1, N + 1))
    print("Решение DOLFINx:")
    print(u_fem[perm].reshape(N + 1, N + 1))
    print("Макс. разница:", np.max(np.abs(u_manual - u_fem)))
    np.testing.assert_allclose(u_manual, u_fem, atol=1e-12, rtol=1e-12)
