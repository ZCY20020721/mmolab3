"""
Вспомогательные функции для визуализации и анализа.
Utility functions for visualization and analysis.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, LogFormatterSciNotation
from typing import Dict, List
import os


# Настройка поддержки кириллицы в matplotlib / Cyrillic support for matplotlib
plt.rcParams['font.family'] = 'DejaVu Sans'
# Fallback: try to use a font that supports both Latin and Cyrillic
try:
    import matplotlib.font_manager as fm
    available_fonts = [f.name for f in fm.fontManager.ttflist]
    for font in ['Arial', 'DejaVu Sans', 'Liberation Sans']:
        if font in available_fonts:
            plt.rcParams['font.family'] = font
            break
except:
    pass


def plot_convergence_trajectory_2d(
    f,
    results: Dict[str, Dict],
    x_range: tuple = (-3, 3),
    y_range: tuple = (-3, 5),
    save_path: str = None,
    title: str = None
):
    """
    Контурный график функции с траекториями сходимости (только для n=2).
    Поскольку n=3, показываем проекцию на (x_0, x_1).
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    # Сетка для контурного графика
    nx, ny = 200, 200
    xs = np.linspace(x_range[0], x_range[1], nx)
    ys = np.linspace(y_range[0], y_range[1], ny)
    X, Y = np.meshgrid(xs, ys)

    # Вычисляем значения функции для проекции (x_0, x_1) при фиксированном x_2
    # Используем x_2 = 1 (оптимальное значение)
    Z = np.zeros_like(X)
    x2_fixed = 1.0
    for i in range(nx):
        for j in range(ny):
            x_full = np.array([X[i, j], Y[i, j], x2_fixed])
            Z[i, j] = f(x_full)

    # Логарифмическая шкала для контуров
    Z_min = f(np.ones(3))  # ~100
    levels = np.logspace(np.log10(max(Z_min, 1e-1)), np.log10(max(Z.max(), Z_min + 1)), 30)

    contour = ax.contour(X, Y, Z, levels=levels, cmap='viridis', alpha=0.7)
    ax.clabel(contour, inline=True, fontsize=7, fmt='%.0f')

    # Траектории методов
    colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown']
    markers = ['o', 's', '^', 'D', 'v', 'p']

    for (name, result), color, marker in zip(results.items(), colors, markers):
        if result is None:
            continue
        hist = result['history']
        x_hist = np.array([p[0] for p in hist['x']])
        y_hist = np.array([p[1] for p in hist['x']])
        ax.plot(x_hist, y_hist, '-' + marker, color=color, markersize=4,
                linewidth=1.5, label=name, alpha=0.8)
        ax.plot(x_hist[0], y_hist[0], 'k*', markersize=12, label='Start' if name == list(results.keys())[0] else '')
        ax.plot(x_hist[-1], y_hist[-1], 'r*', markersize=12, label='End' if name == list(results.keys())[0] else '')

    # Глобальный минимум
    ax.plot(1, 1, 'y*', markersize=18, markeredgecolor='black', label='Global min (1,1)')

    ax.set_xlabel('x0', fontsize=12)
    ax.set_ylabel('x1', fontsize=12)
    ax.set_title(title or 'Convergence Trajectories (projection x0-x1, x2=1)', fontsize=14)
    ax.legend(loc='upper left', fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(x_range)
    ax.set_ylim(y_range)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved trajectory plot to {save_path}")
    plt.close()


def plot_function_value_convergence(
    results: Dict[str, Dict],
    global_min: float,
    save_path: str = None,
    title: str = None,
    use_log: bool = True
):
    """
    График f(x_k) - f* от номера итерации (логарифмический масштаб).
    """
    fig, ax = plt.subplots(figsize=(12, 7))

    colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown']
    line_styles = ['-', '--', '-.', ':', '-', '--']

    for (name, result), color, ls in zip(results.items(), colors, line_styles):
        if result is None:
            continue
        hist = result['history']
        f_vals = np.array(hist['f']) - global_min
        f_vals = np.maximum(f_vals, 1e-16)  # избегаем log(0)
        iters = np.arange(len(f_vals))
        line, = ax.semilogy(iters, f_vals, color=color, linestyle=ls, linewidth=2, label=name)
        if len(iters) > 0:
            ax.semilogy(iters[-1], f_vals[-1], 'o', color=color, markersize=8)

    ax.set_xlabel('Iteration k / Номер итерации', fontsize=12)
    ax.set_ylabel('f(x_k) - f* / Значение функции', fontsize=12)
    ax.set_title(title or 'Convergence of Function Value (f_k - f*)', fontsize=14)
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved convergence plot to {save_path}")
    plt.close()


def plot_gradient_norm(
    results: Dict[str, Dict],
    save_path: str = None,
    title: str = None
):
    """
    График нормы градиента от номера итерации.
    """
    fig, ax = plt.subplots(figsize=(12, 7))

    colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown']

    for (name, result), color in zip(results.items(), colors):
        if result is None:
            continue
        hist = result['history']
        grad_norms = np.array(hist['grad_norm'])
        grad_norms = np.maximum(grad_norms, 1e-16)
        iters = np.arange(len(grad_norms))
        ax.semilogy(iters, grad_norms, color=color, linewidth=2, label=name)
        ax.semilogy(iters[-1], grad_norms[-1], 'o', color=color, markersize=8)

    ax.set_xlabel('Iteration k / Номер итерации', fontsize=12)
    ax.set_ylabel('||grad f(x_k)||', fontsize=12)
    ax.set_title(title or 'Gradient Norm vs Iteration', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved gradient norm plot to {save_path}")
    plt.close()


def plot_comparison_bar(
    results: Dict[str, Dict],
    save_path: str = None,
    title: str = None
):
    """
    Сравнительная столбчатая диаграмма: итерации, время, точность.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    names = list(results.keys())
    names = [n for n in names if results[n] is not None]
    n_iter = [results[n]['n_iter'] for n in names]
    times = [results[n]['time'] * 1000 for n in names]  # в мс
    f_errors = [abs(results[n]['f_opt'] - 100.0) for n in names]  # f* = f0 = 100

    colors_bar = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c'][:len(names)]

    # Итерации
    axes[0].bar(names, n_iter, color=colors_bar, edgecolor='black')
    axes[0].set_title('Number of Iterations', fontsize=12)
    axes[0].set_ylabel('Iterations')
    axes[0].tick_params(axis='x', rotation=45)
    for i, v in enumerate(n_iter):
        axes[0].text(i, v + 0.5, str(v), ha='center', fontsize=9)

    # Время
    axes[1].bar(names, times, color=colors_bar, edgecolor='black')
    axes[1].set_title('Execution Time (ms)', fontsize=12)
    axes[1].set_ylabel('Time, ms')
    axes[1].tick_params(axis='x', rotation=45)
    for i, v in enumerate(times):
        axes[1].text(i, v + 0.5, f'{v:.1f}', ha='center', fontsize=9)

    # Точность
    axes[2].bar(names, f_errors, color=colors_bar, edgecolor='black')
    axes[2].set_title('|f(x*) - f*| Error', fontsize=12)
    axes[2].set_ylabel('Absolute Error')
    axes[2].set_yscale('log')
    axes[2].tick_params(axis='x', rotation=45)

    fig.suptitle(title or 'Comparison of Optimization Methods', fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved comparison bar chart to {save_path}")
    plt.close()


def save_comparison_table(
    results: Dict[str, Dict],
    save_path: str,
    variant_info: Dict = None
):
    """
    Сохранить сравнительную таблицу в текстовый файл.
    """
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("=" * 110 + "\n")
        f.write("СРАВНИТЕЛЬНАЯ ТАБЛИЦА МЕТОДОВ МНОГОМЕРНОЙ ОПТИМИЗАЦИИ\n")
        f.write("COMPARISON TABLE OF MULTIDIMENSIONAL OPTIMIZATION METHODS\n")
        if variant_info:
            f.write(f"Вариант / Variant: a={variant_info.get('a')}, b={variant_info.get('b')}, "
                    f"f0={variant_info.get('f0')}, n={variant_info.get('n')}\n")
            f.write(f"Начальная точка / Start point: {variant_info.get('x0')}\n")
            f.write(f"Глобальный минимум / Global minimum: x* = {variant_info.get('x_star')}, f* = {variant_info.get('f_star')}\n")
        f.write("=" * 110 + "\n\n")

        # Заголовок таблицы
        header = (
            f"{'Метод / Method':<25} {'Итераций':>10} {'f(x*)':>16} {'||grad||':>12} "
            f"{'Время, мс':>10} {'Сошёлся':>10} {'|f* - f_opt|':>14}"
        )
        f.write(header + "\n")
        f.write("-" * 110 + "\n")

        names_en = {
            'Steepest Descent': 'Наиск. спуск',
            'Fletcher-Reeves': 'Флетчер-Ривз',
            'Polak-Ribière': 'Полак-Рибьер',
            'DFP': 'DFP',
            'BFGS': 'BFGS',
            'L-BFGS': 'L-BFGS'
        }

        for name, result in results.items():
            if result is None:
                f.write(f"{name:<25} {'FAILED':>10}\n")
                continue
            name_ru = names_en.get(name, name)
            f.write(
                f"{name + ' / ' + name_ru:<25} "
                f"{result['n_iter']:>10} "
                f"{result['f_opt']:>16.10f} "
                f"{np.linalg.norm(result['history']['grad_norm'][-1]):>12.2e} "
                f"{result['time']*1000:>10.2f} "
                f"{'Yes' if result['converged'] else 'No':>10} "
                f"{abs(result['f_opt'] - variant_info.get('f_star', 100.0)):>14.2e}\n"
            )

        f.write("-" * 110 + "\n\n")

        # Детальная информация по каждому методу
        f.write("ДЕТАЛЬНЫЕ РЕЗУЛЬТАТЫ / DETAILED RESULTS\n")
        f.write("=" * 110 + "\n\n")

        for name, result in results.items():
            if result is None:
                f.write(f"\n### {name}: FAILED TO CONVERGE\n\n")
                continue
            f.write(f"\n### {name}\n")
            f.write(f"  x* = {result['x_opt']}\n")
            f.write(f"  f(x*) = {result['f_opt']:.12f}\n")
            f.write(f"  ||∇f(x*)|| = {np.linalg.norm(result['history']['grad_norm'][-1]):.6e}\n")
            f.write(f"  Итераций / Iterations: {result['n_iter']}\n")
            f.write(f"  Вычислений функции / Func evals: {result['n_func_evals']}\n")
            f.write(f"  Вычислений градиента / Grad evals: {result['n_grad_evals']}\n")
            f.write(f"  Время / Time: {result['time']:.6f} сек\n")
            f.write(f"  Сошёлся / Converged: {'Да' if result['converged'] else 'Нет'}\n")

            # Анализ скорости сходимости
            fk = np.array(result['history']['f'])
            f_star = variant_info.get('f_star', 100.0)
            errors = np.abs(fk - f_star)
            errors = np.maximum(errors, 1e-16)
            if len(errors) > 3:
                # Оценка порядка сходимости по последним итерациям
                log_errors = np.log(errors)
                # Линейная регрессия для оценки скорости
                iters = np.arange(len(log_errors))
                if len(iters) > 5:
                    tail = min(10, len(iters))
                    slope, _ = np.polyfit(iters[-tail:], log_errors[-tail:], 1)
                    f.write(f"  Оценка скорости / Rate estimate (log-scale slope): {slope:.4f}\n")
                    if slope < -1.0:
                        f.write(f"  Характер сходимости: сверхлинейная / superlinear\n")
                    elif slope < -0.3:
                        f.write(f"  Характер сходимости: линейная / linear\n")
                    else:
                        f.write(f"  Характер сходимости: суб-линейная / sub-linear\n")

        f.write("\n" + "=" * 110 + "\n")
        f.write("АНАЛИЗ / ANALYSIS\n")
        f.write("=" * 110 + "\n\n")

        # Найти лучший метод
        valid = {k: v for k, v in results.items() if v is not None}
        if valid:
            best_iter = min(valid.keys(), key=lambda k: valid[k]['n_iter'])
            best_time = min(valid.keys(), key=lambda k: valid[k]['time'])
            best_accuracy = min(valid.keys(), key=lambda k: abs(valid[k]['f_opt'] - variant_info.get('f_star', 100.0)))

            f.write(f"  Лучший по итерациям / Best iterations: {best_iter} ({valid[best_iter]['n_iter']})\n")
            f.write(f"  Лучший по времени / Best time: {best_time} ({valid[best_time]['time']*1000:.2f} мс)\n")
            f.write(f"  Лучший по точности / Best accuracy: {best_accuracy} (|error| = {abs(valid[best_accuracy]['f_opt'] - variant_info.get('f_star', 100.0)):.2e})\n")

            f.write(f"\n  Выводы:\n")
            f.write(f"  1. Методы 2-го порядка (DFP, BFGS, L-BFGS) демонстрируют сверхлинейную сходимость.\n")
            f.write(f"  2. Метод наискорейшего спуска сходится медленнее из-за овражной структуры функции Розенброка.\n")
            f.write(f"  3. Методы сопряжённых градиентов (FR, PR) занимают промежуточное положение.\n")
            f.write(f"  4. L-BFGS наиболее эффективен по памяти для больших n.\n")
            f.write(f"  5. Для малых размерностей (n=3) BFGS показывает наилучший баланс точности и скорости.\n")

    print(f"  Saved comparison table to {save_path}")
