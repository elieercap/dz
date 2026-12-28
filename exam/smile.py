"""Билет 7. Запуск в классическом FEniCS с mshr."""
from dolfin import Point, MeshFunction
from mshr import Circle, Ellipse, generate_mesh
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

disk = Circle(Point(0, 0), 1.0, 96)
left = Ellipse(Point(-0.35, 0.31), 0.15, 0.22, 36)
right = Ellipse(Point(0.35, 0.31), 0.15, 0.22, 36)
moon = Circle(Point(0, -0.13), 0.60, 72) - Circle(Point(0, 0.12), 0.68, 72)
disk.set_subdomain(1, left)
disk.set_subdomain(2, right)
disk.set_subdomain(3, moon)
domain = generate_mesh(disk, 24)
tags = MeshFunction("size_t", domain, domain.topology().dim(), domain.domains())
labels = tags.array()
assert set(labels) == {0, 1, 2, 3}
print("Число ячеек по меткам 0–3", np.bincount(labels.astype(int)))

x, y = domain.coordinates().T
triangles = domain.cells()
colors = ["#fff1c1", "#429f99", "#5377c0", "#ed7355"]
names = ["0  Фон", "1  Левый эллипс", "2  Правый эллипс", "3  Полумесяц"]
fig, ax = plt.subplots(figsize=(7, 7))
ax.tripcolor(x, y, triangles, facecolors=labels, cmap=ListedColormap(colors),
             vmin=-0.5, vmax=3.5)
ax.triplot(x, y, triangles, color="#152946", lw=0.36, alpha=0.7)
ax.set_aspect("equal")
ax.axis("off")
ax.legend(handles=[Patch(color=c, label=n) for c, n in zip(colors, names)],
          loc="upper center", bbox_to_anchor=(0.5, 0.015), ncol=2, frameon=False)
fig.savefig("smile.png", dpi=140, bbox_inches="tight")
plt.show()
