import csv
from pathlib import Path

import numpy as np

from src.analysis import benchmark_variant

# Вариант 2
ALPHA = 0.25


def f(x):
    return np.sin(np.pi * x) + 0.5


def main():
    import matplotlib.pyplot as plt

    sizes = [80, 160, 320, 1000, 5000, 20000]
    rows = benchmark_variant(ALPHA, f, sizes)
    results = Path(__file__).parent / "results"
    results.mkdir(exist_ok=True)
    with (results / "experiment.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print("    N    nnz  Матрица   Абс. невязка   Отн. невязка       Байт")
    for r in rows:
        print(f"{r['N']:5} {r['nnz']:6}  {r['matrix']:7} {r['abs_res']:13.2e}"
              f" {r['rel_res']:14.2e} {r['bytes_used']:10}")

    csr = [r for r in rows if r["matrix"] == "CSR"]
    plt.loglog(sizes, [r["dense_bytes"] for r in csr], "o-", label="Плотная (расчёт)")
    plt.loglog(sizes, [r["bytes_used"] for r in csr], "s-", label="CSR")
    plt.xlabel("Размер системы N")
    plt.ylabel("Память, байт")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(results / "memory.png", dpi=150)
    print("На всех исследованных размерах CSR экономит память, так как хранит"
          " 3N − 2 значения и индексы вместо N² значений.")
    print("Время зависит от загрузки компьютера, поэтому взята медиана пяти запусков.")


if __name__ == "__main__":
    main()
