"""ACO_R и Нелдер-Мид для минимизации функции двух переменных."""

import numpy as np


DEFAULTS = dict(
    archive_size=30, ants=10, q=0.25, xi=0.9, global_share=0.1,
    local_step=0.05, local_limit=160, local_tol=1e-10,
)


class Budget:
    """Учитывает вызовы функции и запоминает каждое улучшение."""

    def __init__(self, f, bounds, max_nfe, constraints):
        self.f = f
        self.lo, self.hi = np.asarray(bounds, dtype=float).T
        self.max_nfe = max_nfe
        self.constraints = tuple(constraints or ())
        self.nfe = 0
        self.best_f = np.inf
        self.best_x = None
        self.best_score = np.inf
        self.leader = None
        self.leader_f = np.inf
        self.history, self.switches, self.snapshots, self.path = [], [], [], []

    def eval(self, x):
        if self.nfe >= self.max_nfe:
            raise RuntimeError("Бюджет исчерпан")
        self.nfe += 1
        fx = float(self.f(x))
        violation = sum(max(0.0, g(x)) for g in self.constraints)
        score = fx + 1e6 * violation
        if self.leader is None or score < self.best_score:
            self.leader, self.best_score, self.leader_f = x.copy(), score, fx
        if violation == 0 and (self.best_x is None or fx < self.best_f):
            self.best_x, self.best_f = x.copy(), fx
            self.path.append(x.copy())
        self.history.append(self.best_f)
        return score

    def snapshot(self, name, points):
        self.snapshots.append((self.nfe, name, points.copy()))

    def result(self):
        feasible = self.best_x is not None
        return dict(x=self.best_x if feasible else self.leader,
                    f=self.best_f if feasible else self.leader_f, feasible=feasible,
                    nfe=self.nfe, history=self.history,
                    switches=self.switches, snapshots=self.snapshots,
                    path=np.array(self.path))


def aco(budget, rng, stop, archive_size, ants, q, xi):
    """Отранжированный архив задаёт смесь гауссовых ядер."""
    k = min(archive_size, stop - budget.nfe)
    archive = rng.uniform(budget.lo, budget.hi, size=(k, 2))
    values = np.array([budget.eval(x) for x in archive])
    order = np.argsort(values, kind="stable")
    archive, values = archive[order], values[order]
    budget.snapshot("Начальный архив", archive)

    weights = np.exp(-0.5 * (np.arange(k) / (q * k)) ** 2)
    weights /= weights.sum()
    while budget.nfe < stop:
        count = min(ants, stop - budget.nfe)
        centers = archive[rng.choice(k, size=count, p=weights)]
        spread = xi * np.abs(centers[:, None] - archive).sum(axis=1) / max(1, k - 1)
        candidates = np.clip(rng.normal(centers, spread), budget.lo, budget.hi)
        candidate_values = np.array([budget.eval(x) for x in candidates])
        all_points = np.concatenate((archive, candidates))
        all_values = np.concatenate((values, candidate_values))
        order = np.argsort(all_values, kind="stable")[:k]
        archive, values = all_points[order], all_values[order]
    budget.snapshot("Архив после ACO_R", archive)


def nelder_mead(budget, start, stop, step, tol, initial_score=None):
    """Локальный поиск в нормированных координатах прямоугольника."""
    width = budget.hi - budget.lo
    unit_start = np.clip((start - budget.lo) / width, 0.0, 1.0)

    def evaluate(point):
        point = np.clip(point, 0.0, 1.0)
        x = np.clip(budget.lo + width * point, budget.lo, budget.hi)
        return point, budget.eval(x)

    simplex = [unit_start]
    values = [budget.eval(start) if initial_score is None else initial_score]
    for axis in range(2):
        if budget.nfe == stop:
            return np.clip(budget.lo + width * np.array(simplex), budget.lo, budget.hi)
        point = unit_start.copy()
        point[axis] += step if point[axis] <= 0.5 else -step
        point, score = evaluate(point)
        simplex.append(point)
        values.append(score)
    simplex, values = np.array(simplex), np.array(values)

    while budget.nfe < stop:
        order = np.argsort(values, kind="stable")
        simplex, values = simplex[order], values[order]
        if np.max(np.abs(simplex[1:] - simplex[0])) <= tol:
            break

        center = (simplex[0] + simplex[1]) / 2
        reflected, fr = evaluate(2 * center - simplex[2])
        if fr < values[0]:
            if budget.nfe < stop:
                expanded, fe = evaluate(center + 2 * (reflected - center))
                if fe < fr:
                    reflected, fr = expanded, fe
            simplex[2], values[2] = reflected, fr
        elif fr < values[1]:
            simplex[2], values[2] = reflected, fr
        elif budget.nfe < stop:
            outside = fr < values[2]
            target = reflected if outside else simplex[2]
            contracted, fc = evaluate(center + 0.5 * (target - center))
            accepted = fc <= fr if outside else fc < values[2]
            if accepted:
                simplex[2], values[2] = contracted, fc
            else:
                for i in range(1, 3):
                    if budget.nfe == stop:
                        break
                    simplex[i], values[i] = evaluate((simplex[0] + simplex[i]) / 2)
        elif fr < values[2]:
            simplex[2], values[2] = reflected, fr
    return np.clip(budget.lo + width * simplex, budget.lo, budget.hi)


def multistart_nm(budget, rng, local_step, local_limit, local_tol):
    if budget.best_x is not None:
        start, score = budget.best_x, budget.best_f
    elif budget.leader is not None:
        start, score = budget.leader, budget.best_score
    else:
        start, score = rng.uniform(budget.lo, budget.hi), None
    points = nelder_mead(budget, start, min(budget.max_nfe, budget.nfe + local_limit),
                         local_step, local_tol, score)
    budget.snapshot("Первый симплекс после уточнения", points)
    while budget.nfe < budget.max_nfe:
        start = rng.uniform(budget.lo, budget.hi)
        points = nelder_mead(budget, start, min(budget.max_nfe, budget.nfe + local_limit),
                             local_step, local_tol)
    budget.snapshot("Последний симплекс", points)


def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    """Минимизирует f в прямоугольнике с точным учётом бюджета."""
    p = {**DEFAULTS, **params}
    if not isinstance(max_nfe, (int, np.integer)) or max_nfe < 1:
        raise ValueError("max_nfe должен быть положительным целым")
    bounds = np.asarray(bounds, dtype=float)
    if (bounds.shape != (2, 2) or not np.isfinite(bounds).all()
            or np.any(bounds[:, 0] >= bounds[:, 1])):
        raise ValueError("Нужны две конечные пары границ с положительной шириной")
    if (p["archive_size"] < 2 or p["ants"] < 1 or p["q"] <= 0 or p["xi"] <= 0
            or not 0 <= p["global_share"] <= 1 or not 0 < p["local_step"] <= 0.5
            or p["local_limit"] < 3 or p["local_tol"] <= 0):
        raise ValueError("Недопустимые параметры метода")
    budget = Budget(f, bounds, max_nfe, constraints)
    rng = np.random.default_rng(seed)
    global_nfe = int(max_nfe * p["global_share"])
    if p["global_share"] > 0:
        aco(budget, rng, max(1, global_nfe), p["archive_size"], p["ants"], p["q"], p["xi"])
    if budget.nfe < max_nfe:
        if budget.nfe:
            budget.switches.append((budget.nfe, "Переход к Нелдеру-Миду"))
        multistart_nm(budget, rng, p["local_step"], p["local_limit"], p["local_tol"])
    return budget.result()
