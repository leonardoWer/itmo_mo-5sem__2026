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
    fig, ax = plt.subplots(figsize=(8, 6.5))
    zl = Z - Z.min() + 1e-9
    cs = ax.contourf(X1, X2, np.log10(zl), levels=40, cmap="viridis", alpha=0.85)
    fig.colorbar(cs, ax=ax, label="lg(f − min f + 1e−9)")
    styles = [("o", "#ffae25", 20), ("s", "#2c7fb8", 45),
              ("^", "#ed75b7", 85), ("D", "#59358e", 60)]
    for (nfe, name, pts), (marker, color, size) in zip(res["snapshots"], styles):
        ax.scatter(pts[:, 0], pts[:, 1], s=size, marker=marker, facecolors="none",
                   edgecolors=color, linewidths=1.2, label=f"{name} (NFE={nfe})")
    path = res["path"]
    if len(path):
        ax.plot(path[:, 0], path[:, 1], color="white", lw=1.1,
                alpha=0.9, label="траектория лучшей точки")
    for p in tf.x_star:
        ax.plot(*p, "w*", ms=14, mec="k", label=None)
    ax.plot(*res["x"], "rx", ms=12, mew=2.5, label="найденное решение")
    ax.set_xlabel("x1"); ax.set_ylabel("x2")
    ax.set_title(f"{tf.title}: популяция и решение (★ — x*)")
    ax.set_aspect("equal")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    fig.tight_layout(); fig.savefig(IMG / "contour.png", dpi=140); plt.close(fig)


def plot_convergence(tf, res):
    h = np.array(res["history"], dtype=float)
    e = np.maximum((h - tf.f_star) / max(1, abs(tf.f_star)), 1e-32)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(np.arange(1, len(e) + 1), e, lw=1.6)
    for nfe, name in res.get("switches", []):
        ax.axvline(nfe, color="gray", ls="--", lw=1)
        ax.text(nfe, 0.96, f"{name} ", rotation=90, va="top", ha="right", fontsize=8,
                transform=ax.get_xaxis_transform(),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
    ax.axhline(tf.eps, color="tab:red", ls=":", label="порог успеха ε")
    ax.set_xlabel("число вычислений f"); ax.set_ylabel("нормированная ошибка лучшего решения")
    ax.set_title("Сходимость"); ax.legend(); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(IMG / "convergence.png", dpi=140); plt.close(fig)


def plot_box(tf, runs, nfe, variants):
    data, labels = [], []
    print("| Метод | Доля успехов | Медиана lg e | Среднее время, с | Медиана f |")
    print("|---|---|---|---|---|")
    for label, params in variants:
        run_once(tf, 1, nfe, **params)  # прогрев
        rows = [run_once(tf, seed, nfe, **params)[0] for seed in range(1, runs + 1)]
        errors = np.array([row["e"] for row in rows])
        log_errors = np.log10(np.maximum(errors, 1e-32))
        data.append(log_errors)
        labels.append(label)
        sr = np.mean([row["success"] for row in rows])
        accuracy = np.median(np.log10(np.maximum(errors, 1e-12)))
        mean_time = np.mean([row["time_s"] for row in rows])
        median_f = np.median([row["f"] for row in rows])
        print(f"| {label} | {sr:.1%} | {accuracy:.4f} | {mean_time:.4f} | {median_f:.6g} |")
    fig, ax = plt.subplots(figsize=(7, 4))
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
    ax.set_title(tf.title); ax.set_xlabel("x1"); ax.set_ylabel("x2")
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
        ("Только ACO_R", {"global_share": 1.0}),
        ("Только Нелдер-Мид", {"global_share": 0.0}),
    ])
    print("Рисунки сохранены в img/")
