"""
Главная программа лабораторной работы №3.
Main program for Lab 3: Multidimensional Optimization Methods.

Вариант 2: a=150, b=2, f0=100, n=3
"""

import sys
import os
import numpy as np

# Добавляем src в путь
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rosenbrock import Rosenbrock
from methods import steepest_descent, fletcher_reeves, polak_ribiere, dfp, bfgs, lbfgs
from utils import (
    plot_convergence_trajectory_2d,
    plot_function_value_convergence,
    plot_gradient_norm,
    plot_comparison_bar,
    save_comparison_table
)


def main():
    # ============================================================
    # Параметры варианта 2 / Variant 2 parameters
    # ============================================================
    a = 150.0
    b = 2.0
    f0 = 100.0
    n = 3

    # Параметры алгоритмов / Algorithm parameters
    eps1 = 1e-6      # точность по градиенту
    eps2 = 1e-6      # точность по аргументу и функции
    max_iter = 2000
    line_search_tol = 1e-8
    interval_a = 0.0
    interval_b = 10.0

    # Начальная точка / Starting point
    x0 = np.array([-2.0, -2.0, -2.0])

    # Директории для результатов / Output directories
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    imagine_dir = os.path.join(base_dir, 'imagine')
    result_dir = os.path.join(base_dir, 'result')
    os.makedirs(imagine_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)

    print("=" * 70)
    print("ЛАБОРАТОРНАЯ РАБОТА №3 / LAB 3")
    print("Методы многомерного поиска / Multidimensional Optimization")
    print("=" * 70)
    print(f"Вариант 2: a={a}, b={b}, f0={f0}, n={n}")
    print(f"Начальная точка: x0 = {x0}")
    print(f"Глобальный минимум: x* = {np.ones(n)}, f* = {f0}")
    print(f"Параметры: eps1={eps1}, eps2={eps2}, max_iter={max_iter}")
    print("=" * 70)

    # Создание объекта функции
    ros = Rosenbrock(a=a, b=b, f0=f0, n=n)

    # Проверка градиента функции в начальной точке
    print(f"\nCheck at x0 / Проверка в x0:")
    print(f"  f(x0) = {ros.f(x0):.6f}")
    print(f"  grad f(x0) = {ros.grad(x0)}")
    print(f"  ||grad f(x0)|| = {np.linalg.norm(ros.grad(x0)):.6e}")

    # Проверка в глобальном минимуме
    x_star = ros.global_minimum
    print(f"\nCheck at global minimum / Проверка в глобальном минимуме x*={x_star}:")
    print(f"  f(x*) = {ros.f(x_star):.12f}")
    print(f"  ||grad f(x*)|| = {np.linalg.norm(ros.grad(x_star)):.6e}")

    # ============================================================
    # Запуск всех методов / Run all methods
    # ============================================================
    results = {}

    print("\n" + "-" * 70)
    print("ЗАПУСК МЕТОДОВ / RUNNING METHODS")
    print("-" * 70)

    # 1. Наискорейший градиентный спуск
    print("\n[1/6] Метод наискорейшего спуска / Steepest Descent...")
    try:
        results['Steepest Descent'] = steepest_descent(
            ros.f, ros.grad, x0, eps1=eps1, eps2=eps2, max_iter=max_iter,
            interval_a=interval_a, interval_b=interval_b,
            line_search_tol=line_search_tol, verbose=True
        )
        print(f"  Готово: x*={results['Steepest Descent']['x_opt']}, "
              f"f*={results['Steepest Descent']['f_opt']:.10f}, "
              f"iters={results['Steepest Descent']['n_iter']}")
    except Exception as e:
        print(f"  ОШИБКА: {e}")
        results['Steepest Descent'] = None

    # 2. Флетчер-Ривз
    print("\n[2/6] Метод Флетчера-Ривза / Fletcher-Reeves...")
    try:
        results['Fletcher-Reeves'] = fletcher_reeves(
            ros.f, ros.grad, x0, eps1=eps1, eps2=eps2, max_iter=max_iter,
            interval_a=interval_a, interval_b=interval_b,
            line_search_tol=line_search_tol, verbose=True
        )
        print(f"  Готово: x*={results['Fletcher-Reeves']['x_opt']}, "
              f"f*={results['Fletcher-Reeves']['f_opt']:.10f}, "
              f"iters={results['Fletcher-Reeves']['n_iter']}")
    except Exception as e:
        print(f"  ОШИБКА: {e}")
        results['Fletcher-Reeves'] = None

    # 3. Полак-Рибьер
    print("\n[3/6] Метод Полака-Рибьера / Polak-Ribière...")
    try:
        results['Polak-Ribière'] = polak_ribiere(
            ros.f, ros.grad, x0, eps1=eps1, eps2=eps2, max_iter=max_iter,
            interval_a=interval_a, interval_b=interval_b,
            line_search_tol=line_search_tol, verbose=True
        )
        print(f"  Готово: x*={results['Polak-Ribière']['x_opt']}, "
              f"f*={results['Polak-Ribière']['f_opt']:.10f}, "
              f"iters={results['Polak-Ribière']['n_iter']}")
    except Exception as e:
        print(f"  ОШИБКА: {e}")
        results['Polak-Ribière'] = None

    # 4. DFP
    print("\n[4/6] Метод DFP / Davidon-Fletcher-Powell...")
    try:
        results['DFP'] = dfp(
            ros.f, ros.grad, x0, eps1=eps1, eps2=eps2, max_iter=max_iter,
            interval_a=interval_a, interval_b=interval_b,
            line_search_tol=line_search_tol, verbose=True
        )
        print(f"  Готово: x*={results['DFP']['x_opt']}, "
              f"f*={results['DFP']['f_opt']:.10f}, "
              f"iters={results['DFP']['n_iter']}")
    except Exception as e:
        print(f"  ОШИБКА: {e}")
        results['DFP'] = None

    # 5. BFGS
    print("\n[5/6] Метод BFGS...")
    try:
        results['BFGS'] = bfgs(
            ros.f, ros.grad, x0, eps1=eps1, eps2=eps2, max_iter=max_iter,
            interval_a=interval_a, interval_b=interval_b,
            line_search_tol=line_search_tol, verbose=True
        )
        print(f"  Готово: x*={results['BFGS']['x_opt']}, "
              f"f*={results['BFGS']['f_opt']:.10f}, "
              f"iters={results['BFGS']['n_iter']}")
    except Exception as e:
        print(f"  ОШИБКА: {e}")
        results['BFGS'] = None

    # 6. L-BFGS
    print("\n[6/6] Метод L-BFGS (m=5)...")
    try:
        results['L-BFGS'] = lbfgs(
            ros.f, ros.grad, x0, eps1=eps1, eps2=eps2, max_iter=max_iter,
            interval_a=interval_a, interval_b=interval_b,
            line_search_tol=line_search_tol, memory_size=5, use_wolfe=True,
            verbose=True
        )
        print(f"  Готово: x*={results['L-BFGS']['x_opt']}, "
              f"f*={results['L-BFGS']['f_opt']:.10f}, "
              f"iters={results['L-BFGS']['n_iter']}")
    except Exception as e:
        print(f"  ОШИБКА: {e}")
        results['L-BFGS'] = None

    # ============================================================
    # Вывод сводных результатов / Summary results
    # ============================================================
    print("\n" + "=" * 70)
    print("СВОДНЫЕ РЕЗУЛЬТАТЫ / SUMMARY")
    print("=" * 70)
    print(f"{'Method':<22} {'Iter':>6} {'f(x*)':>16} {'||grad||':>12} {'Time,ms':>10} {'Conv':>6}")
    print("-" * 70)
    for name, result in results.items():
        if result is None:
            print(f"{name:<22} {'FAIL':>6}")
        else:
            print(f"{name:<22} {result['n_iter']:>6} {result['f_opt']:>16.10f} "
                  f"{np.linalg.norm(result['history']['grad_norm'][-1]):>12.2e} "
                  f"{result['time']*1000:>10.2f} {'Yes' if result['converged'] else 'No':>6}")

    # ============================================================
    # Построение графиков / Generate plots
    # ============================================================
    print("\n" + "-" * 70)
    print("ПОСТРОЕНИЕ ГРАФИКОВ / GENERATING PLOTS")
    print("-" * 70)

    # График сходимости f_k - f*
    plot_function_value_convergence(
        results,
        global_min=f0,
        save_path=os.path.join(imagine_dir, 'convergence_f_value.png'),
        title=f'Function Convergence f_k - f*\nVariant 2: a={a}, b={b}, f0={f0}, n={n}'
    )

    # График нормы градиента
    plot_gradient_norm(
        results,
        save_path=os.path.join(imagine_dir, 'gradient_norm.png'),
        title=f'Gradient Norm ||grad f(x_k)||\nVariant 2: a={a}, b={b}, f0={f0}, n={n}'
    )

    # Сравнительная столбчатая диаграмма
    plot_comparison_bar(
        results,
        save_path=os.path.join(imagine_dir, 'comparison_bar.png'),
        title=f'Method Comparison\nVariant 2: a={a}, b={b}, f0={f0}, n={n}'
    )

    # Контурный график с траекториями (проекция x0-x1)
    plot_convergence_trajectory_2d(
        ros.f,
        results,
        x_range=(-3, 3),
        y_range=(-3, 5),
        save_path=os.path.join(imagine_dir, 'trajectory_2d.png'),
        title=f'Trajectories (projection x0-x1, x2=1)\nVariant 2: a={a}, b={b}, f0={f0}, n={n}'
    )

    # ============================================================
    # Сохранение результатов / Save results
    # ============================================================
    print("\n" + "-" * 70)
    print("СОХРАНЕНИЕ РЕЗУЛЬТАТОВ / SAVING RESULTS")
    print("-" * 70)

    variant_info = {
        'a': a, 'b': b, 'f0': f0, 'n': n,
        'x0': x0.tolist(),
        'x_star': x_star.tolist(),
        'f_star': f0
    }

    # Сравнительная таблица
    save_comparison_table(
        results,
        save_path=os.path.join(result_dir, 'comparison_table.txt'),
        variant_info=variant_info
    )

    # Сохранение численных результатов в JSON-подобном формате
    with open(os.path.join(result_dir, 'raw_results.txt'), 'w', encoding='utf-8') as f:
        f.write("RAW RESULTS FOR VARIANT 2\n")
        f.write("=" * 60 + "\n")
        for name, result in results.items():
            f.write(f"\n[{name}]\n")
            if result is None:
                f.write("  FAILED\n")
                continue
            f.write(f"  x_opt = {result['x_opt'].tolist()}\n")
            f.write(f"  f_opt = {result['f_opt']:.15f}\n")
            f.write(f"  n_iter = {result['n_iter']}\n")
            f.write(f"  n_func_evals = {result['n_func_evals']}\n")
            f.write(f"  n_grad_evals = {result['n_grad_evals']}\n")
            f.write(f"  time = {result['time']:.6f} s\n")
            f.write(f"  converged = {result['converged']}\n")

            # Сохраняем историю сходимости для анализа
            hist = result['history']
            f.write(f"  history_size = {len(hist['f'])}\n")
            f.write(f"  f_history = {[float(v) for v in hist['f']]}\n")
            f.write(f"  grad_norm_history = {[float(v) for v in hist['grad_norm']]}\n")

    print(f"\nВсе результаты сохранены в: {result_dir}")
    print(f"Все изображения сохранены в: {imagine_dir}")

    print("\n" + "=" * 70)
    print("ЛАБОРАТОРНАЯ РАБОТА №3 ЗАВЕРШЕНА / LAB 3 COMPLETED")
    print("=" * 70)

    return results


if __name__ == '__main__':
    main()
