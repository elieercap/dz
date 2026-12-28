"""Билеты 2, 5, 9. Интегральное среднее на нижней стороне квадрата."""
import numpy as np
from mpi4py import MPI
from dolfinx import mesh, fem
from dolfinx.fem.petsc import LinearProblem
import ufl

k, f, g, h = 2.0, 1.0, 0.0, -0.05

def solve(N):
    domain = mesh.create_unit_square(MPI.COMM_SELF, N, N)
    V = fem.functionspace(domain, ("Lagrange", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    fixed = fem.locate_dofs_geometrical(
        V, lambda x: np.isclose(x[0], 0) | np.isclose(x[1], 1))
    bc = fem.dirichletbc(np.float64(g), fixed, V)

    bottom = mesh.locate_entities_boundary(domain, 1, lambda x: np.isclose(x[1], 0))
    right = mesh.locate_entities_boundary(domain, 1, lambda x: np.isclose(x[0], 1))
    edges = np.concatenate((bottom, right))
    labels = np.concatenate((np.full_like(bottom, 1), np.full_like(right, 2)))
    order = np.argsort(edges)
    tags = mesh.meshtags(domain, 1, edges[order], labels[order])
    ds = ufl.Measure("ds", domain=domain, subdomain_data=tags)

    # В билете h — производная по внешней нормали, поэтому справа стоит +k*h.
    a = k*ufl.dot(ufl.grad(u), ufl.grad(v))*ufl.dx
    L = f*v*ufl.dx + k*h*v*ds(1) + k*h*v*ds(2)
    problem = LinearProblem(a, L, bcs=[bc], petsc_options_prefix="average_",
                            petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
    uh = problem.solve()
    length = fem.assemble_scalar(fem.form(1.0*ds(1)))
    integral = fem.assemble_scalar(fem.form(uh*ds(1)))
    assert np.isclose(length, 1.0)
    return integral / length

for N in (32, 64, 128, 256):
    print(f"N = {N:3d}, среднее снизу = {solve(N):.10f}")
