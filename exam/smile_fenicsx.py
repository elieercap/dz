"""Билет 7. Альтернативный вариант для DOLFINx 0.10, Gmsh и PyVista."""
import gmsh
import numpy as np
import pyvista as pv
from mpi4py import MPI
from dolfinx import plot
from dolfinx.io import gmsh as gmshio

gmsh.initialize()
try:
    gmsh.model.add("smile")
    occ = gmsh.model.occ
    face = occ.addDisk(0, 0, 0, 1, 1)
    eyes = []
    for x in (-0.35, 0.35):
        eye = occ.addDisk(x, 0.31, 0, 0.22, 0.15)
        occ.rotate([(2, eye)], x, 0.31, 0, 0, 0, 1, np.pi / 2)
        eyes.append((2, eye))

    # Полумесяц — разность двух кругов.
    outer = occ.addDisk(0, -0.13, 0, 0.60, 0.60)
    inner = occ.addDisk(0, 0.12, 0, 0.68, 0.68)
    mouth, _ = occ.cut([(2, outer)], [(2, inner)])

    # Общие границы подобластей совпадают с рёбрами сетки.
    _, parts = occ.fragment([(2, face)], eyes + mouth)
    occ.synchronize()
    background = set(parts[0]).difference(*parts[1:])
    for tag, region in enumerate([background, *parts[1:]], start=1):
        gmsh.model.addPhysicalGroup(2, [s for dim, s in region], tag)

    gmsh.option.setNumber("Mesh.MeshSizeMax", 0.068)
    gmsh.model.mesh.generate(2)
    data = gmshio.model_to_mesh(gmsh.model, MPI.COMM_SELF, 0, gdim=2)
finally:
    gmsh.finalize()

grid = pv.UnstructuredGrid(*plot.vtk_mesh(data.mesh))
tags = data.cell_tags
labels = np.full(grid.n_cells, -1, dtype=np.int32)
labels[tags.indices] = tags.values - 1  # 0 — фон, 1 и 2 — глаза, 3 — улыбка
assert set(labels) == {0, 1, 2, 3}
print("Число треугольников по меткам 0–3:", np.bincount(labels))
grid.cell_data["region"] = labels
grid.plot(scalars="region", cpos="xy", show_edges=True, edge_color="#454555",
          cmap=["#ffe185", "#37aca6", "#6285ce", "#fb7555"], lighting=False,
          show_axes=False, show_scalar_bar=False, zoom=1.28,
          window_size=(800, 800), screenshot="smile_fenicsx.png")
