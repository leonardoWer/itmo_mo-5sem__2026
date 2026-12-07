"""Линии уровня и геометрия условных экстремумов варианта 13."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from matplotlib.patches import Circle

from lab3 import CONSTRAINTS, F, VARIABLES, solve_problem


def main():
    _, _, _, candidates = solve_problem()
    x, y = VARIABLES
    center = sp.solve([sp.diff(F, v) for v in VARIABLES], VARIABLES)
    cx, cy = (float(center[v]) for v in VARIABLES)
    radius = float(sp.sqrt(-CONSTRAINTS[0].subs({x: 0, y: 0})))
    objective = sp.lambdify(VARIABLES, F, "numpy")

    fig, (geometry, along_circle) = plt.subplots(
        1, 2, figsize=(12, 5.7), layout="constrained", width_ratios=(1, 1.15)
    )
    geometry.add_patch(Circle((0, 0), radius, fill=False, color="#153552",
                              linewidth=2.6, label=r"$h=0$"))
    far_x, far_y = map(float, candidates[-1].point)
    geometry.plot((far_x, cx), (far_y, cy), linestyle=":", color="#64748b")
    geometry.scatter([0, cx], [0, cy], color="#153552", s=18, zorder=5)
    geometry.annotate("O", (0, 0), xytext=(8, 3), textcoords="offset points")
    geometry.annotate("C (1, -2)", (cx, cy), xytext=(-10, -16),
                      textcoords="offset points", ha="right")

    angles = np.linspace(0, 2 * np.pi, 721)
    along_circle.plot(angles, objective(radius * np.cos(angles), radius * np.sin(angles)),
                      color="#153552", linewidth=2.4)
    for candidate, label, color in zip(
        candidates, ("Минимум", "Максимум"), ("#007a69", "#b54722")
    ):
        px, py = map(float, candidate.point)
        level = float(candidate.value)
        angle = np.arctan2(py, px) % (2 * np.pi)

        # Уровень f = k имеет центр C и радиус sqrt(k).
        geometry.add_patch(Circle((cx, cy), np.sqrt(level), fill=False, color=color,
                                  linewidth=1.5, label=f"f = {level:.3f}"))
        tangent = np.array([-py, px]) / radius
        endpoints = np.array([px, py]) + np.array([[-0.42], [0.42]]) * tangent
        geometry.plot(*endpoints.T, linestyle="--", color=color, linewidth=1.8, zorder=3)
        geometry.scatter(px, py, s=60, color=color, edgecolor="white", zorder=5)
        geometry.annotate(label, (px, py), xytext=(0, 24), textcoords="offset points",
                          color=color, ha="center", weight="bold")

        along_circle.vlines(angle, 0, level, color=color, alpha=0.45, linestyle=":")
        along_circle.scatter(angle, level, s=60, color=color, edgecolor="white", zorder=5)
        along_circle.annotate(f"{label}\nf = {level:.3f}", (angle, level),
                              xytext=(0, 12), textcoords="offset points",
                              color=color, ha="center", weight="bold")

    geometry.set(xlim=(-1.8, 1.85), ylim=(-2.38, 1.55), xlabel="x", ylabel="y",
                 title="Допустимая окружность и линии уровня")
    geometry.set_aspect("equal")
    geometry.legend(loc="lower left", framealpha=0.96)
    along_circle.set(xlim=(0, 2 * np.pi), ylim=(0, 12.35), xlabel=r"Угол $t$",
                     ylabel=r"$f(\cos t,\sin t)$", title="Значение функции вдоль окружности")
    along_circle.set_xticks(np.arange(5) * np.pi / 2,
                           ["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
    for axis in (geometry, along_circle):
        axis.grid(alpha=0.22)
        axis.set_axisbelow(True)

    output = Path(__file__).with_name("lagrange_geometry.png")
    fig.savefig(output, dpi=165)
    plt.close(fig)
    print(f"Графики сохранены: {output}")


if __name__ == "__main__":
    main()
