"""Билет №7. Диффузия-реакция, Дирихле слева и Робин справа."""
import numpy as np
from mpi4py import MPI
from dolfinx import mesh, fem
from dolfinx.fem.petsc import LinearProblem
import ufl

N = 100
k, r, f, g, alpha, uR = 1.0, 0.1, 1.0, 0.0, 1e3, 0.1
domain = mesh.create_unit_interval(MPI.COMM_SELF, N)
V = fem.functionspace(domain, ("Lagrange", 1))
u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
left = fem.locate_dofs_geometrical(V, lambda x: np.isclose(x[0], 0))
bc = fem.dirichletbc(np.float64(g), left, V)

# В одномерной задаче ds(1) обозначает правую точку с меткой 1.
right = mesh.locate_entities_boundary(domain, 0, lambda x: np.isclose(x[0], 1))
tags = mesh.meshtags(domain, 0, right, np.ones_like(right))
ds = ufl.Measure("ds", domain=domain, subdomain_data=tags)
a = (k * ufl.dot(ufl.grad(u), ufl.grad(v)) + r*u*v)*ufl.dx + alpha*u*v*ds(1)
L = f*v*ufl.dx + alpha*uR*v*ds(1)
problem = LinearProblem(a, L, bcs=[bc], petsc_options_prefix="ticket7_",
                        petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
uh = problem.solve()

x = V.tabulate_dof_coordinates()[:, 0]
order = np.argsort(x)
i = np.argmax(uh.x.array[order])
dof = order[i]
print(f"Индекс слева с нуля = {i}, DOF = {dof}, x = {x[dof]:.6f}, u = {uh.x.array[dof]:.10f}")

# Проверка по точному решению с u(0)=0 и условием Робина справа.
m = np.sqrt(r/k)
C = (k*m*(f/r)*np.sinh(m) + alpha*(uR + (f/r)*(np.cosh(m)-1))) / (
    k*m*np.cosh(m) + alpha*np.sinh(m))
exact = (f/r)*(1-np.cosh(m*x)) + C*np.sinh(m*x)
print("Максимальная ошибка в узлах =", np.max(np.abs(uh.x.array-exact)))
print("Координата максимума точного решения =", np.arctanh(C*r/f)/m)
print("Номер при счёте с единицы =", i + 1)
print("Соседние узлы и максимум:")
for j in range(max(0, i-1), min(N, i+1)+1):
    print(f"{j:3d}  x = {x[order[j]]:.3f}  u = {uh.x.array[order[j]]:.10f}")
assert i == np.argmax(exact[order])
