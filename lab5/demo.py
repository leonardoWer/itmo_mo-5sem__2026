"""
Визуализация для отчёта. Создаёт в папке img/:
  contour.png      — линии уровня, популяция в моменты snapshots и траектория лучшего решения
  convergence.png  — сходимость (lg ошибки от числа вычислений) с моментами переключения методов
  boxplot.png      — гибрид против отдельных компонентов (серия запусков)
  surface.png      — 3D-поверхность функции

    python demo.py --func himmelblau --runs 30
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from functions import get_function
from run import run_once

IMG = Path(__file__).with_name("img")


def grid(tf, n=300):
    x1 = np.linspace(*tf.bounds[0], n)
    x2 = np.linspace(*tf.bounds[1], n)
    X1, X2 = np.meshgrid(x1, x2)
    Z = np.apply_along_axis(tf, 0, np.stack([X1, X2]))
    return X1, X2, Z


def plot_contour(tf, res, X1, X2, Z):

    snapshots = res["snapshots"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    ax = axes[0, 0]
    zl = Z - Z.min() + 1e-9
    cs = ax.contourf(X1, X2, np.log10(zl), levels=40, cmap="viridis")
    fig.colorbar(cs, ax=ax, label="lg(f − минимум по сетке + 10⁻⁹)", shrink=0.85)
    if snapshots:
        nfe, name, pts = snapshots[0]
        ax.scatter(*pts.T, s=22, facecolors="none", edgecolors="#ff9e1b",
                   label=f"{name} · NFE {nfe}")
    path = res["path"]
    if len(path):
        ax.plot(*path.T, color="white", lw=1.2, label="Улучшения рекорда")
    ax.scatter(*np.asarray(tf.x_star).T, marker="*", c="white", edgecolors="black",
               s=75, label="Известные минимумы")
    ax.scatter(*res["x"], marker="x", c="#cc2929", s=65, zorder=5, label="Итог поиска")
    ax.set_title(f"{tf.title}: вся область")
    ax.set_aspect("equal")
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8)

    for panel in axes.flat[1:]:
        panel.set_visible(False)
    for panel, (nfe, name, pts) in zip(list(axes.flat)[1:], snapshots[1:]):
        panel.set_visible(True)
        center = (pts.max(axis=0) + pts.min(axis=0)) / 2
        delta = pts - center
        radius = max(1.25 * np.max(np.abs(delta)), 1e-12)
        panel.scatter(*delta.T, facecolors="none", edgecolors="#165983", s=32)
        panel.set(xlim=(-radius, radius), ylim=(-radius, radius), aspect="equal")
        panel.set_title(f"{name} · NFE {nfe}", fontsize=10)
        panel.set_xlabel(f"x₁ − ({center[0]:.15f})", fontsize=8)
        panel.set_ylabel(f"x₂ − ({center[1]:.15f})", fontsize=8)
        panel.ticklabel_format(style="sci", scilimits=(-2, 2), useOffset=False)
        panel.tick_params(labelsize=8)
        panel.grid(alpha=0.25)
    fig.savefig(IMG / "contour.png", dpi=150)
    plt.close(fig)


def plot_convergence(tf, res):
    h = np.array(res["history"], dtype=float)
    e = np.maximum((h - tf.f_star) / max(1, abs(tf.f_star)), 1e-32)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(np.arange(1, len(e) + 1), e, lw=1.6)
    for nfe, name in res.get("switches", []):
        ax.axvline(nfe, color="gray", ls="--", lw=1, label=f"{name} · NFE {nfe}")
    ax.axhline(tf.eps, color="tab:red", ls=":", label="порог успеха ε")
    ax.set_xlabel("число вычислений f"); ax.set_ylabel("нормированная ошибка лучшего решения")
    ax.set_title("Сходимость · seed=1"); ax.legend(); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(IMG / "convergence.png", dpi=140); plt.close(fig)


def plot_box(tf, runs, nfe, variants):

    data, labels = [], []
    print("| Метод | Успех | A | Q | Медиана времени, с | Медиана f | Медиана NFE до успеха |")
    print("|---|---|---|---|---|---|---|")
    for label, params in variants:
        run_once(tf, 1, nfe, **params)  # прогрев
        trials = [run_once(tf, seed, nfe, **params) for seed in range(1, runs + 1)]
        rows = [row for row, _ in trials]
        errors = np.array([row["e"] for row in rows])
        data.append(np.log10(np.maximum(errors, 1e-32)))
        labels.append(label)
        score = np.log10(np.maximum(errors, 1e-12))
        q1, q3 = np.percentile(score, [25, 75])
        first_hits = []
        for _, result in trials:
            hits = np.flatnonzero(tf.error(np.asarray(result["history"])) <= tf.eps)
            if hits.size:
                first_hits.append(hits[0] + 1)
        first_hit = f"{np.median(first_hits):g}" if first_hits else "нет успехов"
        success = np.mean([row["success"] for row in rows])
        median_time = np.median([row["time_s"] for row in rows])
        median_f = np.median([row["f"] for row in rows])
        print(f"| {label} | {success:.1%} | {np.median(score):.4f} | {q3-q1:.4f} | "
              f"{median_time:.4f} | {median_f:.6g} | {first_hit} |")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot(data)
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.axhline(np.log10(tf.eps), color="tab:red", ls=":", label="порог успеха ε")
    ax.set_ylabel("lg нормированной ошибки (минимум −32)"); ax.set_title(f"Гибрид и компоненты, {runs} запусков")
    ax.legend(); fig.tight_layout(); fig.savefig(IMG / "boxplot.png", dpi=140); plt.close(fig)


def plot_surface(X1, X2, Z, tf):
    fig = plt.figure(figsize=(6.5, 5))
    ax = fig.add_subplot(projection="3d")
    s = slice(None, None, 3)
    ax.plot_surface(X1[s, s], X2[s, s], Z[s, s], cmap="viridis", lw=0, antialiased=True)
    ax.set_title(tf.title); ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_zlabel("f(x₁, x₂)")
    fig.tight_layout(); fig.savefig(IMG / "surface.png", dpi=140); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--func", default="himmelblau")
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--nfe", type=int, default=10_000)
    a = ap.parse_args()
    if a.runs < 1 or a.nfe < 1:
        ap.error("Нужны положительные --runs и --nfe")
    IMG.mkdir(exist_ok=True)
    tf = get_function(a.func)
    out, res = run_once(tf, 1, a.nfe)
    print(f"x* = ({out['x1']:.6f}, {out['x2']:.6f})  f = {out['f']:.10g}  время = {out['time_s']:.4f} с")
    X1, X2, Z = grid(tf)
    plot_contour(tf, res, X1, X2, Z)
    plot_convergence(tf, res)
    plot_surface(X1, X2, Z, tf)
    plot_box(tf, a.runs, a.nfe, [
        ("ACO_R + Нелдер-Мид", {}),
        ("ACO_R", {"global_share": 1.0}),
        ("Нелдер-Мид с перезапусками", {"global_share": 0.0}),
    ])
    print("Рисунки сохранены в img/")
