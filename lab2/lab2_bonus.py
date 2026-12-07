"""Поиск константы Липшица через вторую производную."""

import numpy as np
import sympy as sp
from sympy.calculus.util import continuous_domain

from lab2 import broken_lines, estimate_lipschitz, test1_sin, test2_rastrigin_1d


def lipschitz_from_second_derivative(expression, x, a, b):
    """Возвращает точное L и точки, в которых сравнивались модули f'."""
    interval = sp.Interval(a, b)
    if not isinstance(interval, sp.Interval) or not all(
        endpoint.is_finite for endpoint in (interval.start, interval.end)
    ):
        raise ValueError("Нужен конечный отрезок a < b")

    first = sp.diff(expression, x)
    second = sp.diff(first, x)
    try:
        smooth = all(
            interval.is_subset(continuous_domain(function, x, sp.S.Reals)) is True
            for function in (expression, first, second)
        )
    except NotImplementedError:
        smooth = False
    if not smooth:
        raise ValueError("Не удалось подтвердить непрерывность функции и производных на отрезке")

    candidates = {interval.start, interval.end}
    if second != 0:
        roots = sp.solveset(second, x, domain=interval)
        if roots != sp.S.EmptySet and not isinstance(roots, sp.FiniteSet):
            raise ValueError("Не удалось получить конечный список всех корней f'' на отрезке")
        candidates.update(roots)

    candidates = tuple(sorted(candidates, key=float))
    lipschitz = sp.Max(*(sp.simplify(sp.Abs(first.subs(x, point))) for point in candidates))
    return lipschitz, candidates


def main():
    x = sp.Symbol("x", real=True)
    eps = 1e-3
    examples = (
        ("x + sin(πx)", x + sp.sin(sp.pi * x), test1_sin, -2, 2),
        (
            "Растригин", x**2 - 10 * sp.cos(2 * sp.pi * x) + 10,
            test2_rastrigin_1d, -sp.Rational(3, 2), 2,
        ),
    )
    for name, expression, function, a, b in examples:
        exact, candidates = lipschitz_from_second_derivative(expression, x, a, b)
        # Округляем L вверх при передаче в численный метод.
        upper = np.nextafter(float(exact), np.inf) if exact else eps / float(b - a)
        result = broken_lines(function, float(a), float(b), eps, L=upper)
        if not result.converged:
            raise RuntimeError(f"{name}: {result.stop_reason}")

        print(f"{name} на [{a}, {b}]")
        print(f"  точек сравнения: {len(candidates)}, L = {float(exact):.9f}")
        print(f"  старая сеточная оценка с запасом: {estimate_lipschitz(function, float(a), float(b)):.9f}")
        print(f"  x ≈ {result.x_min:.9f}, f(x) ≈ {result.f_min:.9f}")
        print(f"  итераций: {result.iterations}, разрыв: {result.gap:.3e}, eps: {eps:g}")


if __name__ == "__main__":
    main()
