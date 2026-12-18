"""2.5.2. Второе уравнение из п. 1 раздела 1.7, с. 39."""
import os
import sys
import pyvista as pv
from dolfinx import plot
import numpy as np
from mpi4py import MPI
from dolfinx import mesh, fem
import ufl

# Та же сетка, что в 2.5.1. Номер ячейки можно менять от 0 до 31.
domain = mesh.create_unit_square(MPI.COMM_SELF, 4, 4, mesh.CellType.triangle)
ci = 12
V = fem.functionspace(domain, ("Lagrange", 1))
u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)

# -div(k grad u) = f, u = g на всей границе.
k, f, g = 1.0, 10.0, 0.7
a = fem.form(k * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx)
L = fem.form(f * v * ufl.dx)

def boundary(x):
    return (np.isclose(x[0], 0) | np.isclose(x[0], 1) |
            np.isclose(x[1], 0) | np.isclose(x[1], 1))

dofs = fem.locate_dofs_geometrical(V, boundary)
bcs = [fem.dirichletbc(np.float64(g), dofs, V)]
A = fem.assemble_matrix(a, bcs=bcs)
b = fem.assemble_vector(L)
fem.apply_lifting(b.array, [a], [bcs])
fem.set_bc(b.array, bcs)
uh = fem.Function(V)
uh.x.array[:] = np.linalg.solve(A.to_dense(), b.array)

xy = V.tabulate_dof_coordinates()
values = uh.x.array
print("Общее количество DOF:", len(values))
print("DOF      x      y      u")
for i, (x, y, _) in enumerate(xy):
    print(f"{i:3d}   {x:5.2f}  {y:5.2f}  {values[i]:.8f}")

# Для CG1 на треугольнике среднее по трём DOF равно значению в центре.
cell_dofs = V.dofmap.cell_dofs(ci)
print(f"\nЯчейка {ci}, индексы DOF:", cell_dofs)
print("Значения u:", values[cell_dofs])
print("Среднее по DOF ячейки:", np.mean(values[cell_dofs]))

# Строим сетку по пространству V, чтобы номера точек совпали с индексами DOF.
grid = pv.UnstructuredGrid(*plot.vtk_mesh(V))
grid.point_data["u"] = values.real
headless = sys.platform.startswith("linux") and not os.getenv("DISPLAY")
p = pv.Plotter(off_screen=headless or pv.OFF_SCREEN, window_size=(1050, 960))
p.set_background("white")
p.add_mesh(grid, scalars="u", cmap="viridis", show_edges=True, lighting=False,
           edge_color="#17273c", line_width=2,
           scalar_bar_args=dict(title="u(x, y)", vertical=True, position_x=0.90,
                                position_y=0.18, height=0.64, width=0.08,
                                color="black", fmt="%.3f"))
# Контур и подписи трёх DOF выбранной ячейки.
triangle = grid.points[cell_dofs]
p.add_mesh(pv.lines_from_points(triangle, close=True), color="#ff633c",
           line_width=7, lighting=False)
p.add_point_labels(triangle, [str(i) for i in cell_dofs], font_size=23,
                   point_size=14, point_color="#ff633c", text_color="black",
                   shape_color="white", shape_opacity=1, always_visible=True)
p.add_text(f"CG1   |   cell {ci}   |   mean = {np.mean(values[cell_dofs]):.6f}",
           position="upper_left", color="#17273c", font_size=14)
p.view_xy()
p.camera.zoom(1.12)
p.show(screenshot="task_2_5_2.png")
