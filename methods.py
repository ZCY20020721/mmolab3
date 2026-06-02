"""
Реализация методов многомерной оптимизации.
Implementation of multidimensional optimization methods.

Методы / Methods:
1. Наискорейший градиентный спуск / Steepest Gradient Descent
2. Флетчер-Ривз / Fletcher-Reeves (Conjugate Gradient)
3. Полак-Рибьер / Polak-Ribière (Conjugate Gradient)
4. DFP / Davidon-Fletcher-Powell (Quasi-Newton)
5. BFGS / Broyden-Fletcher-Goldfarb-Shanno (Quasi-Newton)
6. L-BFGS / Limited-memory BFGS
"""

import numpy as np
import time
from typing import Callable, Dict, Any, Optional
from line_search import golden_section_search, wolfe_line_search


def steepest_descent(
    f: Callable,
    grad: Callable,
    x0: np.ndarray,
    eps1: float = 1e-6,
    eps2: float = 1e-6,
    max_iter: int = 1000,
    interval_a: float = 0.0,
    interval_b: float = 10.0,
    line_search_tol: float = 1e-8,
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Метод наискорейшего градиентного спуска.
    x_{k+1} = x_k - α_k ∇f(x_k)
    """
    xk = np.asarray(x0, dtype=float).copy()
    n = len(xk)
    history = {'x': [xk.copy()], 'f': [f(xk)], 'grad_norm': [np.linalg.norm(grad(xk))]}
    n_func_evals = 1
    n_grad_evals = 0
    start_time = time.time()

    for k in range(max_iter):
        gk = grad(xk)
        n_grad_evals += 1
        grad_norm = np.linalg.norm(gk)

        if verbose and k % 50 == 0:
            print(f"  SD iter {k}: f={history['f'][-1]:.6e}, |grad|={grad_norm:.6e}")

        # Критерий окончания 1: норма градиента
        if grad_norm < eps1:
            if verbose:
                print(f"  SD converged: |grad| < eps1 at iter {k}")
            break

        # Направление поиска
        dk = -gk

        # Одномерный поиск шага
        alpha_k = golden_section_search(
            f, xk, dk, a=interval_a, b=interval_b, tol=line_search_tol
        )
        n_func_evals += 100  # ~оценка

        # Следующая точка
        xk_new = xk + alpha_k * dk
        fk_new = f(xk_new)
        n_func_evals += 1

        # Критерий окончания 2: двукратное условие
        if k >= 1:
            cond1 = np.linalg.norm(xk_new - xk) < eps2
            cond2 = abs(fk_new - history['f'][-1]) < eps2
            if cond1 and cond2:
                prev_cond1 = np.linalg.norm(xk - history['x'][-2]) < eps2
                prev_cond2 = abs(history['f'][-1] - history['f'][-2]) < eps2
                if prev_cond1 and prev_cond2:
                    if verbose:
                        print(f"  SD converged: double criterion at iter {k}")
                    xk = xk_new
                    break

        xk = xk_new
        history['x'].append(xk.copy())
        history['f'].append(fk_new)
        history['grad_norm'].append(np.linalg.norm(grad(xk)))

    elapsed = time.time() - start_time
    return {
        'x_opt': xk,
        'f_opt': f(xk),
        'n_iter': len(history['f']) - 1,
        'n_func_evals': n_func_evals,
        'n_grad_evals': n_grad_evals,
        'time': elapsed,
        'history': history,
        'converged': np.linalg.norm(grad(xk)) < eps1,
        'method': 'Steepest Descent'
    }


def fletcher_reeves(
    f: Callable,
    grad: Callable,
    x0: np.ndarray,
    eps1: float = 1e-6,
    eps2: float = 1e-6,
    max_iter: int = 1000,
    interval_a: float = 0.0,
    interval_b: float = 10.0,
    line_search_tol: float = 1e-8,
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Метод Флетчера-Ривза (сопряжённые градиенты).
    d₀ = -∇f(x₀)
    d_k = -∇f(x_k) + w_{k-1} * d_{k-1}
    w_{k-1} = ||∇f(x_k)||² / ||∇f(x_{k-1})||²
    """
    xk = np.asarray(x0, dtype=float).copy()
    n_func_evals = 1
    n_grad_evals = 0
    start_time = time.time()

    gk = grad(xk)
    n_grad_evals += 1
    dk = -gk
    history = {'x': [xk.copy()], 'f': [f(xk)], 'grad_norm': [np.linalg.norm(gk)]}
    prev_grad_norm_sq = np.dot(gk, gk)

    for k in range(max_iter):
        grad_norm = np.linalg.norm(gk)

        if verbose and k % 50 == 0:
            print(f"  FR iter {k}: f={history['f'][-1]:.6e}, |grad|={grad_norm:.6e}")

        if grad_norm < eps1:
            if verbose:
                print(f"  FR converged: |grad| < eps1 at iter {k}")
            break

        # Одномерный поиск
        alpha_k = golden_section_search(
            f, xk, dk, a=interval_a, b=interval_b, tol=line_search_tol
        )
        n_func_evals += 100

        xk_new = xk + alpha_k * dk
        gk_new = grad(xk_new)
        n_grad_evals += 1
        fk_new = f(xk_new)
        n_func_evals += 1

        # Критерий окончания
        if k >= 1:
            cond1 = np.linalg.norm(xk_new - xk) < eps2
            cond2 = abs(fk_new - history['f'][-1]) < eps2
            if cond1 and cond2:
                prev_cond1 = np.linalg.norm(xk - history['x'][-2]) < eps2
                prev_cond2 = abs(history['f'][-1] - history['f'][-2]) < eps2
                if prev_cond1 and prev_cond2:
                    if verbose:
                        print(f"  FR converged: double criterion at iter {k}")
                    xk = xk_new
                    gk = gk_new
                    break

        # Вычисление w_k и нового направления (формула Флетчера-Ривза)
        curr_grad_norm_sq = np.dot(gk_new, gk_new)
        wk = curr_grad_norm_sq / prev_grad_norm_sq
        dk_new = -gk_new + wk * dk

        # Сброс направления если оно перестало быть направлением спуска
        if np.dot(dk_new, gk_new) >= 0:
            dk_new = -gk_new
            wk = 0.0

        xk = xk_new
        gk = gk_new
        dk = dk_new
        prev_grad_norm_sq = curr_grad_norm_sq

        history['x'].append(xk.copy())
        history['f'].append(f(xk))
        history['grad_norm'].append(np.linalg.norm(gk))

    elapsed = time.time() - start_time
    return {
        'x_opt': xk,
        'f_opt': f(xk),
        'n_iter': len(history['f']) - 1,
        'n_func_evals': n_func_evals,
        'n_grad_evals': n_grad_evals,
        'time': elapsed,
        'history': history,
        'converged': np.linalg.norm(grad(xk)) < eps1,
        'method': 'Fletcher-Reeves'
    }


def polak_ribiere(
    f: Callable,
    grad: Callable,
    x0: np.ndarray,
    eps1: float = 1e-6,
    eps2: float = 1e-6,
    max_iter: int = 1000,
    interval_a: float = 0.0,
    interval_b: float = 10.0,
    line_search_tol: float = 1e-8,
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Метод Полака-Рибьера (сопряжённые градиенты).
    w_{k-1} = <∇f(x_k), ∇f(x_k) - ∇f(x_{k-1})> / ||∇f(x_{k-1})||²
    Сброс направления каждые n шагов: w_{k-1} = 0 при k mod n == 0.
    """
    xk = np.asarray(x0, dtype=float).copy()
    n = len(xk)
    n_func_evals = 1
    n_grad_evals = 0
    start_time = time.time()

    gk = grad(xk)
    n_grad_evals += 1
    dk = -gk
    history = {'x': [xk.copy()], 'f': [f(xk)], 'grad_norm': [np.linalg.norm(gk)]}
    gk_prev = gk.copy()

    for k in range(max_iter):
        grad_norm = np.linalg.norm(gk)

        if verbose and k % 50 == 0:
            print(f"  PR iter {k}: f={history['f'][-1]:.6e}, |grad|={grad_norm:.6e}")

        if grad_norm < eps1:
            if verbose:
                print(f"  PR converged: |grad| < eps1 at iter {k}")
            break

        # Одномерный поиск
        alpha_k = golden_section_search(
            f, xk, dk, a=interval_a, b=interval_b, tol=line_search_tol
        )
        n_func_evals += 100

        xk_new = xk + alpha_k * dk
        gk_new = grad(xk_new)
        n_grad_evals += 1
        fk_new = f(xk_new)
        n_func_evals += 1

        # Критерий окончания
        if k >= 1:
            cond1 = np.linalg.norm(xk_new - xk) < eps2
            cond2 = abs(fk_new - history['f'][-1]) < eps2
            if cond1 and cond2:
                prev_cond1 = np.linalg.norm(xk - history['x'][-2]) < eps2
                prev_cond2 = abs(history['f'][-1] - history['f'][-2]) < eps2
                if prev_cond1 and prev_cond2:
                    if verbose:
                        print(f"  PR converged: double criterion at iter {k}")
                    xk = xk_new
                    gk = gk_new
                    break

        # Вычисление w_k (формула Полака-Рибьера)
        if (k + 1) % n == 0:
            wk = 0.0  # Сброс каждые n шагов
        else:
            dg = gk_new - gk_prev
            numerator = np.dot(gk_new, dg)
            denominator = np.dot(gk_prev, gk_prev)
            wk = max(0.0, numerator / max(denominator, 1e-15))

        dk_new = -gk_new + wk * dk

        # Сброс если не направление спуска
        if np.dot(dk_new, gk_new) >= 0:
            dk_new = -gk_new
            wk = 0.0

        xk = xk_new
        gk_prev = gk.copy()
        gk = gk_new
        dk = dk_new

        history['x'].append(xk.copy())
        history['f'].append(f(xk))
        history['grad_norm'].append(np.linalg.norm(gk))

    elapsed = time.time() - start_time
    return {
        'x_opt': xk,
        'f_opt': f(xk),
        'n_iter': len(history['f']) - 1,
        'n_func_evals': n_func_evals,
        'n_grad_evals': n_grad_evals,
        'time': elapsed,
        'history': history,
        'converged': np.linalg.norm(grad(xk)) < eps1,
        'method': 'Polak-Ribière'
    }


def dfp(
    f: Callable,
    grad: Callable,
    x0: np.ndarray,
    eps1: float = 1e-6,
    eps2: float = 1e-6,
    max_iter: int = 1000,
    interval_a: float = 0.0,
    interval_b: float = 10.0,
    line_search_tol: float = 1e-8,
    reset_every_n: bool = True,
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Метод Девидона-Флетчера-Пауэлла (DFP).
    x_{k+1} = x_k - α_k G_{k+1} ∇f(x_k)
    G_{k+1} = G_k + ΔG_k

    ΔG_k = Δx_k Δx_k^T / (Δx_k^T Δg_k) - (G_k Δg_k)(G_k Δg_k)^T / (Δg_k^T G_k Δg_k)
    """
    xk = np.asarray(x0, dtype=float).copy()
    n = len(xk)
    n_func_evals = 1
    n_grad_evals = 0
    start_time = time.time()

    gk = grad(xk)
    n_grad_evals += 1
    Gk = np.eye(n)  # G_0 = E
    history = {'x': [xk.copy()], 'f': [f(xk)], 'grad_norm': [np.linalg.norm(gk)]}

    for k in range(max_iter):
        grad_norm = np.linalg.norm(gk)

        if verbose and k % 50 == 0:
            print(f"  DFP iter {k}: f={history['f'][-1]:.6e}, |grad|={grad_norm:.6e}")

        if grad_norm < eps1:
            if verbose:
                print(f"  DFP converged: |grad| < eps1 at iter {k}")
            break

        # Сброс матрицы каждые n шагов (для глобальной сходимости)
        if reset_every_n and k > 0 and k % n == 0:
            Gk = np.eye(n)

        # Направление поиска
        dk = -Gk @ gk

        # Одномерный поиск
        alpha_k = golden_section_search(
            f, xk, dk, a=interval_a, b=interval_b, tol=line_search_tol
        )
        n_func_evals += 100

        xk_new = xk + alpha_k * dk
        gk_new = grad(xk_new)
        n_grad_evals += 1
        fk_new = f(xk_new)
        n_func_evals += 1

        # Критерий окончания
        if k >= 1:
            cond1 = np.linalg.norm(xk_new - xk) < eps2
            cond2 = abs(fk_new - history['f'][-1]) < eps2
            if cond1 and cond2:
                prev_cond1 = np.linalg.norm(xk - history['x'][-2]) < eps2
                prev_cond2 = abs(history['f'][-1] - history['f'][-2]) < eps2
                if prev_cond1 and prev_cond2:
                    if verbose:
                        print(f"  DFP converged: double criterion at iter {k}")
                    xk = xk_new
                    gk = gk_new
                    break

        # Обновление DFP
        dx = (xk_new - xk).reshape(-1, 1)  # Δx_k
        dg = (gk_new - gk).reshape(-1, 1)  # Δg_k

        dxT_dg = (dx.T @ dg).item()
        G_dg = Gk @ dg
        dgT_G_dg = (dg.T @ G_dg).item()

        if abs(dxT_dg) > 1e-15 and abs(dgT_G_dg) > 1e-15:
            delta_G = (dx @ dx.T) / dxT_dg - (G_dg @ G_dg.T) / dgT_G_dg
            Gk = Gk + delta_G

        xk = xk_new
        gk = gk_new

        history['x'].append(xk.copy())
        history['f'].append(f(xk))
        history['grad_norm'].append(np.linalg.norm(gk))

    elapsed = time.time() - start_time
    return {
        'x_opt': xk,
        'f_opt': f(xk),
        'n_iter': len(history['f']) - 1,
        'n_func_evals': n_func_evals,
        'n_grad_evals': n_grad_evals,
        'time': elapsed,
        'history': history,
        'converged': np.linalg.norm(grad(xk)) < eps1,
        'method': 'DFP'
    }


def bfgs(
    f: Callable,
    grad: Callable,
    x0: np.ndarray,
    eps1: float = 1e-6,
    eps2: float = 1e-6,
    max_iter: int = 1000,
    interval_a: float = 0.0,
    interval_b: float = 10.0,
    line_search_tol: float = 1e-8,
    reset_every_n: bool = True,
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Метод BFGS.
    H_{k+1} = (I - ρ_k s_k y_k^T) H_k (I - ρ_k y_k s_k^T) + ρ_k s_k s_k^T
    """
    xk = np.asarray(x0, dtype=float).copy()
    n = len(xk)
    n_func_evals = 1
    n_grad_evals = 0
    start_time = time.time()

    gk = grad(xk)
    n_grad_evals += 1
    Hk = np.eye(n)  # H_0 = I
    history = {'x': [xk.copy()], 'f': [f(xk)], 'grad_norm': [np.linalg.norm(gk)]}

    for k in range(max_iter):
        grad_norm = np.linalg.norm(gk)

        if verbose and k % 50 == 0:
            print(f"  BFGS iter {k}: f={history['f'][-1]:.6e}, |grad|={grad_norm:.6e}")

        if grad_norm < eps1:
            if verbose:
                print(f"  BFGS converged: |grad| < eps1 at iter {k}")
            break

        # Сброс матрицы
        if reset_every_n and k > 0 and k % n == 0:
            Hk = np.eye(n)

        # Направление поиска
        dk = -Hk @ gk

        # Одномерный поиск
        alpha_k = golden_section_search(
            f, xk, dk, a=interval_a, b=interval_b, tol=line_search_tol
        )
        n_func_evals += 100

        xk_new = xk + alpha_k * dk
        gk_new = grad(xk_new)
        n_grad_evals += 1
        fk_new = f(xk_new)
        n_func_evals += 1

        # Критерий окончания
        if k >= 1:
            cond1 = np.linalg.norm(xk_new - xk) < eps2
            cond2 = abs(fk_new - history['f'][-1]) < eps2
            if cond1 and cond2:
                prev_cond1 = np.linalg.norm(xk - history['x'][-2]) < eps2
                prev_cond2 = abs(history['f'][-1] - history['f'][-2]) < eps2
                if prev_cond1 and prev_cond2:
                    if verbose:
                        print(f"  BFGS converged: double criterion at iter {k}")
                    xk = xk_new
                    gk = gk_new
                    break

        # Обновление BFGS
        sk = (xk_new - xk).reshape(-1, 1)  # s_k
        yk = (gk_new - gk).reshape(-1, 1)  # y_k

        rho_k_inv = (yk.T @ sk).item()
        if abs(rho_k_inv) > 1e-15:
            rho_k = 1.0 / rho_k_inv
            I = np.eye(n)
            # H_{k+1} = (I - ρ_k s_k y_k^T) H_k (I - ρ_k y_k s_k^T) + ρ_k s_k s_k^T
            M1 = I - rho_k * (sk @ yk.T)
            M2 = I - rho_k * (yk @ sk.T)
            Hk = M1 @ Hk @ M2 + rho_k * (sk @ sk.T)

        xk = xk_new
        gk = gk_new

        history['x'].append(xk.copy())
        history['f'].append(f(xk))
        history['grad_norm'].append(np.linalg.norm(gk))

    elapsed = time.time() - start_time
    return {
        'x_opt': xk,
        'f_opt': f(xk),
        'n_iter': len(history['f']) - 1,
        'n_func_evals': n_func_evals,
        'n_grad_evals': n_grad_evals,
        'time': elapsed,
        'history': history,
        'converged': np.linalg.norm(grad(xk)) < eps1,
        'method': 'BFGS'
    }


def lbfgs(
    f: Callable,
    grad: Callable,
    x0: np.ndarray,
    eps1: float = 1e-6,
    eps2: float = 1e-6,
    max_iter: int = 1000,
    interval_a: float = 0.0,
    interval_b: float = 10.0,
    line_search_tol: float = 1e-8,
    memory_size: int = 5,
    use_wolfe: bool = True,
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Метод L-BFGS (Limited-memory BFGS).
    Хранит только m последних пар (s_i, y_i).
    Направление вычисляется через двухпетлевую рекурсию.
    """
    xk = np.asarray(x0, dtype=float).copy()
    n = len(xk)
    n_func_evals = 1
    n_grad_evals = 0
    start_time = time.time()

    gk = grad(xk)
    n_grad_evals += 1
    history = {'x': [xk.copy()], 'f': [f(xk)], 'grad_norm': [np.linalg.norm(gk)]}

    # Хранилище для пар (s_i, y_i)
    s_list = []  # list of s_i = x_{i+1} - x_i
    y_list = []  # list of y_i = ∇f(x_{i+1}) - ∇f(x_i)
    rho_list = []  # list of ρ_i = 1/(y_i^T s_i)

    for k in range(max_iter):
        grad_norm = np.linalg.norm(gk)

        if verbose and k % 50 == 0:
            print(f"  L-BFGS iter {k}: f={history['f'][-1]:.6e}, |grad|={grad_norm:.6e}")

        if grad_norm < eps1:
            if verbose:
                print(f"  L-BFGS converged: |grad| < eps1 at iter {k}")
            break

        # Вычисление направления через двухпетлевую рекурсию
        dk = -two_loop_recursion(gk, s_list, y_list, rho_list)

        # Линейный поиск
        if use_wolfe:
            alpha_k = wolfe_line_search(f, grad, xk, dk)
        else:
            alpha_k = golden_section_search(
                f, xk, dk, a=interval_a, b=interval_b, tol=line_search_tol
            )
        n_func_evals += 100

        xk_new = xk + alpha_k * dk
        gk_new = grad(xk_new)
        n_grad_evals += 1
        fk_new = f(xk_new)
        n_func_evals += 1

        # Критерий окончания
        if k >= 1:
            cond1 = np.linalg.norm(xk_new - xk) < eps2
            cond2 = abs(fk_new - history['f'][-1]) < eps2
            if cond1 and cond2:
                prev_cond1 = np.linalg.norm(xk - history['x'][-2]) < eps2
                prev_cond2 = abs(history['f'][-1] - history['f'][-2]) < eps2
                if prev_cond1 and prev_cond2:
                    if verbose:
                        print(f"  L-BFGS converged: double criterion at iter {k}")
                    xk = xk_new
                    gk = gk_new
                    break

        # Сохранение новой пары (s_k, y_k)
        sk = xk_new - xk
        yk = gk_new - gk
        yTs = np.dot(yk, sk)

        if yTs > 1e-15:
            s_list.append(sk.copy())
            y_list.append(yk.copy())
            rho_list.append(1.0 / yTs)

            # Ограничение памяти
            if len(s_list) > memory_size:
                s_list.pop(0)
                y_list.pop(0)
                rho_list.pop(0)

        xk = xk_new
        gk = gk_new

        history['x'].append(xk.copy())
        history['f'].append(f(xk))
        history['grad_norm'].append(np.linalg.norm(gk))

    elapsed = time.time() - start_time
    return {
        'x_opt': xk,
        'f_opt': f(xk),
        'n_iter': len(history['f']) - 1,
        'n_func_evals': n_func_evals,
        'n_grad_evals': n_grad_evals,
        'time': elapsed,
        'history': history,
        'converged': np.linalg.norm(grad(xk)) < eps1,
        'method': 'L-BFGS'
    }


def two_loop_recursion(
    gk: np.ndarray,
    s_list: list,
    y_list: list,
    rho_list: list
) -> np.ndarray:
    """
    Двухпетлевая рекурсия L-BFGS для вычисления направления.
    L-BFGS two-loop recursion for direction computation.

    q = ∇f(x_k)
    Первый цикл (обратный):
        for i = k-1 down to k-m:
            α_i = ρ_i * s_i^T * q
            q = q - α_i * y_i
    γ_k = s_{k-1}^T y_{k-1} / (y_{k-1}^T y_{k-1})  (масштабирование)
    r = γ_k * q
    Второй цикл (прямой):
        for i = k-m to k-1:
            β = ρ_i * y_i^T * r
            r = r + s_i * (α_i - β)
    d_k = -r
    """
    m = len(s_list)
    if m == 0:
        return gk

    q = gk.copy()
    alpha_list = []

    # Первый цикл (обратный)
    for i in range(m - 1, -1, -1):
        alpha_i = rho_list[i] * np.dot(s_list[i], q)
        alpha_list.append(alpha_i)
        q = q - alpha_i * y_list[i]

    # Масштабирование H_0^k
    if m > 0:
        y_last = y_list[-1]
        s_last = s_list[-1]
        gamma_k = np.dot(s_last, y_last) / max(np.dot(y_last, y_last), 1e-15)
    else:
        gamma_k = 1.0

    r = gamma_k * q

    # Второй цикл (прямой)
    for i in range(m):
        idx = m - 1 - i  # индекс в alpha_list сохранён в обратном порядке
        beta = rho_list[i] * np.dot(y_list[i], r)
        r = r + s_list[i] * (alpha_list[idx] - beta)

    return r
