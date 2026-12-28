"""Билеты 3, 6, 10. Производная решения CG1 постоянна на каждом отрезке."""
import numpy as np
from mpi4py import MPI
from dolfinx import mesh, fem
from dolfinx.fem.petsc import LinearProblem
import ufl

N = 10
k, f, h, alpha, uR = 1.0, 5.0, 2.0, 1.0, 1.0
domain = mesh.create_interval(MPI.COMM_SELF, N, [1.0, 2.0])
V = fem.functionspace(domain, ("Lagrange", 1))
u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
left = mesh.locate_entities_boundary(domain, 0, lambda x: np.isclose(x[0], 1))
right = mesh.locate_entities_boundary(domain, 0, lambda x: np.isclose(x[0], 2))
ends = np.concatenate((left, right))
order = np.argsort(ends)
tags = mesh.meshtags(domain, 0, ends[order], np.array([1, 2], dtype=np.int32)[order])
ds = ufl.Measure("ds", domain=domain, subdomain_data=tags)

# Слева задан поток -k*du/dn = h. Справа условие Робина.
a = k*ufl.dot(ufl.grad(u), ufl.grad(v))*ufl.dx + alpha*u*v*ds(2)
L = f*v*ufl.dx - h*v*ds(1) + alpha*uR*v*ds(2)
problem = LinearProblem(a, L, petsc_options_prefix="slopes_",
                        petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
uh = problem.solve()
x = V.tabulate_dof_coordinates()[:, 0]
values = uh.x.array
np.testing.assert_allclose(values, 4.5 + 2*(x-1) - 2.5*(x-1)**2, atol=1e-11, rtol=0)

print("Слева  Ячейка DOLFINx   Отрезок       du_h/dx")
rows = []
for ci in range(N):
    i, j = V.dofmap.cell_dofs(ci)
    slope = (values[j]-values[i]) / (x[j]-x[i])
    rows.append((min(x[i], x[j]), max(x[i], x[j]), ci, slope))
for number, (a0, a1, ci, slope) in enumerate(sorted(rows)):
    print(f"{number:4d} {ci:10d}        [{a0:.1f}, {a1:.1f}]   {slope:6.2f}")
    assert np.isclose(slope, 2 - 5*((a0+a1)/2 - 1))
