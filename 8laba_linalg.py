import numpy as np
import ufl
from mpi4py import MPI
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem

n = 30  # Число разбиений по каждой оси

domain = mesh.create_unit_square(MPI.COMM_WORLD, n, n)
V = fem.functionspace(domain, ("Lagrange", 1))


# Точное решение для вычисления правой части и граничных значений
def exact(x, cos):
    return cos(2 * np.pi * x[0]) * cos(2 * np.pi * x[1])


x = ufl.SpatialCoordinate(domain)
f = -ufl.div(ufl.grad(exact(x, ufl.cos)))

# Условие Дирихле на всей границе квадрата
u_bc = fem.Function(V)
u_bc.interpolate(lambda x: exact(x, np.cos))
dim = domain.topology.dim - 1
facets = mesh.locate_entities_boundary(domain, dim, lambda x: np.full(x.shape[1], True))
dofs = fem.locate_dofs_topological(V, dim, facets)
bc = fem.dirichletbc(u_bc, dofs)

# Вариационная постановка задачи
u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
L = f * v * ufl.dx

# Метод сопряжённых градиентов с неполным LU-разложением
problem = LinearProblem(
    a, L, bcs=[bc],
    petsc_options_prefix="poisson_cg_",
    petsc_options={
        "ksp_type": "cg",
        "pc_type": "ilu",
        "ksp_rtol": 1e-6,
        "ksp_atol": 1e-10,
        "ksp_max_it": 1000,
        "ksp_error_if_not_converged": True,
    },
)

uh = problem.solve()
print(f"Сетка: {n} × {n}")
print("Количество итераций:", problem.solver.getIterationNumber())
