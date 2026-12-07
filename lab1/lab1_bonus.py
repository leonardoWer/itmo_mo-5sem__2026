"""Двойственная и целочисленная задачи для варианта 13."""

from itertools import product

from lab1_task3__simplex import SimplexSolver


C = (3, 1, 2, 4)
A = ((2, 1, 1, 0), (1, 0, 1, 1), (0, 1, 0, 1))
B = (8, 6, 4)


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def is_primal_feasible(point):
    left = [dot(row, point) for row in A]
    return min(point) >= 0 and left[0] <= B[0] and left[1] == B[1] and left[2] >= B[2]


def solve_dual():
    # В решателе третья переменная равна -y3, поэтому её столбец меняет знак.
    dual_matrix = [(a1, a2, -a3) for a1, a2, a3 in zip(*A)]
    objective = (B[0], B[1], -B[2])
    solver = SimplexSolver(
        objective, dual_matrix, C, [">="] * len(C), maximize=False, free_vars={1}
    )
    status, point, _ = solver.solve()
    if status != "optimal":
        raise RuntimeError(f"Двойственная задача: {status}")
    return point[0], point[1], -point[2]


def solve_integer():
    # Из второго ограничения x4 определяется однозначно.
    feasible = []
    for x1, x2, x3 in product(range(B[0] // 2 + 1), range(B[0] + 1), range(B[1] + 1)):
        point = (x1, x2, x3, B[1] - x1 - x3)
        if is_primal_feasible(point):
            feasible.append(point)
    best_value = max(dot(C, point) for point in feasible)
    best_points = [point for point in feasible if dot(C, point) == best_value]
    return best_points, best_value, len(feasible)


def main():
    solver = SimplexSolver(C, A, B, ["<=", "=", ">="], maximize=True)
    status, primal, _ = solver.solve()
    if status != "optimal" or not is_primal_feasible(primal):
        raise RuntimeError(f"Не найден допустимый оптимум прямой задачи: {status}")

    dual = solve_dual()
    dual_left = [dot(column, dual) for column in zip(*A)]
    if dual[0] < 0 or dual[2] > 0 or any(lhs < rhs for lhs, rhs in zip(dual_left, C)):
        raise RuntimeError("Нарушены ограничения двойственной задачи")

    integer_points, integer_value, count = solve_integer()
    primal_value = dot(C, primal)
    dual_value = dot(B, dual)
    if not integer_value <= primal_value == dual_value:
        raise RuntimeError("Не сошлись оценки оптимума")

    print(f"Прямая задача: x = ({', '.join(map(str, primal))}), Z = {primal_value}")
    print(f"Двойственная задача: y = ({', '.join(map(str, dual))}), D = {dual_value}")
    print(f"Левые части двойственных ограничений: {', '.join(map(str, dual_left))}")
    print(f"Целочисленная задача: x = {integer_points}, Z = {integer_value}")
    print(f"Допустимых целочисленных точек: {count}")


if __name__ == "__main__":
    main()
