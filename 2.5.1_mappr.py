"""2.5.1. Структурированная сетка по примерам demo2."""
import os
import sys
import pyvista as pv
from dolfinx import plot
import numpy as np
from mpi4py import MPI
from dolfinx import mesh

# Все индексы и таблицы относятся к одной сетке на одном процессе.
domain = mesh.create_unit_square(MPI.COMM_SELF, 4, 4, mesh.CellType.triangle)
tdim = domain.topology.dim
domain.topology.create_connectivity(tdim, 0)
domain.topology.create_connectivity(0, tdim)
cell_to_vertices = domain.topology.connectivity(tdim, 0)
cells = np.arange(domain.topology.index_map(tdim).size_local, dtype=np.int32)
vertices = np.arange(domain.topology.index_map(0).size_local, dtype=np.int32)

# Как в demo2_each_vertex_and_coordinates, различаем индексы узлов и геометрии.
geom_idx = mesh.entities_to_geometry(domain, 0, vertices, False).ravel()
xy = domain.geometry.x[geom_idx, :2]
midpoints = mesh.compute_midpoints(domain, tdim, cells)

print("Число ячеек:", len(cells), " Число узлов:", len(vertices))
print("Ячейка   Центр (x, y)          Индексы узлов")
for ci in cells:
    x, y = midpoints[ci, :2]
    print(f"{ci:4d}     ({x:.6f}, {y:.6f})  {cell_to_vertices.links(ci)}")

print("\nКоординаты всех узлов:")
for vi in vertices:
    x, y = xy[vi]
    print(f"{vi:3d}  ({x:.2f}, {y:.2f})")

boundary = mesh.locate_entities_boundary(
    domain, 0, lambda x: np.ones(x.shape[1], dtype=bool)
)
print("\nГраничные узлы:", len(boundary))
for vi in np.sort(boundary):
    x, y = xy[vi]
    print(f"{vi:3d}  ({x:.2f}, {y:.2f})")

# Визуализация по примеру demo2_mesh_editor.py.
grid = pv.UnstructuredGrid(*plot.vtk_mesh(domain))
headless = sys.platform.startswith("linux") and not os.getenv("DISPLAY")
p = pv.Plotter(off_screen=headless or pv.OFF_SCREEN, window_size=(960, 960))
p.set_background("white")
p.add_mesh(grid, color="#edf5fa", show_edges=True, edge_color="#8199ad",
           line_width=2, lighting=False)

# Узлы на границе выделяем красным, внутренние узлы — синим.
points = domain.geometry.x[geom_idx]
for ids, color in [(boundary, "#cb4435"), (np.setdiff1d(vertices, boundary), "#175a99")]:
    p.add_points(points[ids], point_size=14, color=color)
    p.add_point_labels(points[ids] + [0.009, 0.006, 0], [str(i) for i in ids], text_color=color,
                       font_size=21, bold=True, shape=None, show_points=False,
                       always_visible=True)

# В центре каждого треугольника указываем его номер.
p.add_points(midpoints, point_size=6, color="#087668")
p.add_point_labels(midpoints + [0.005, 0.0, 0], [str(i) for i in cells], text_color="#087668",
                   font_size=17, shape=None, show_points=False, always_visible=True)
p.view_xy()
p.camera.zoom(1.23)
p.show(screenshot="task_2_5_1.png")
