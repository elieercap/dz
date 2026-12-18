"""2.5.1. Структурированная сетка по примерам demo2."""
import pyvista as pv
import numpy as np
from mpi4py import MPI
from dolfinx import plot, mesh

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

grid = pv.UnstructuredGrid(*plot.vtk_mesh(domain))
grid.plot(cpos="xy", show_edges=True, show_axes=False)
