"""
Методы одномерного поиска для определения оптимального шага.
One-dimensional search methods for optimal step size determination.

Реализованы:
1. Метод золотого сечения (Golden-section search)
2. Метод дихотомии (Dichotomy / bisection for derivative)
"""

import numpy as np
from typing import Callable


def golden_section_search(
    f: Callable[[np.ndarray], float],
    xk: np.ndarray,
    dk: np.ndarray,
    a: float = 0.0,
    b: float = 10.0,
    tol: float = 1e-6,
    max_iter: int = 100
) -> float:
    """
    Метод золотого сечения для поиска α* = argmin f(xk + α*dk).

    Golden-section search for α* = argmin f(xk + α*dk).

    Parameters
    ----------
    f : callable — целевая функция / objective function
    xk : np.ndarray — текущая точка / current point
    dk : np.ndarray — направление поиска / search direction
    a, b : float — границы интервала поиска / search interval bounds
    tol : float — точность / tolerance
    max_iter : int — максимальное число итераций / max iterations

    Returns
    -------
    alpha : float — оптимальный шаг / optimal step size
    """
    phi = lambda alpha: f(xk + alpha * dk)

    # Золотое сечение / Golden ratio
    tau = (np.sqrt(5.0) - 1.0) / 2.0  # ≈ 0.618

    alpha_l = a
    alpha_r = b

    # Начальные точки
    alpha_1 = alpha_r - tau * (alpha_r - alpha_l)
    alpha_2 = alpha_l + tau * (alpha_r - alpha_l)

    phi_1 = phi(alpha_1)
    phi_2 = phi(alpha_2)

    for _ in range(max_iter):
        if phi_1 < phi_2:
            alpha_r = alpha_2
            alpha_2 = alpha_1
            phi_2 = phi_1
            alpha_1 = alpha_r - tau * (alpha_r - alpha_l)
            phi_1 = phi(alpha_1)
        else:
            alpha_l = alpha_1
            alpha_1 = alpha_2
            phi_1 = phi_2
            alpha_2 = alpha_l + tau * (alpha_r - alpha_l)
            phi_2 = phi(alpha_2)

        if abs(alpha_r - alpha_l) < tol:
            break

    return (alpha_l + alpha_r) / 2.0


def dichotomy_search(
    f: Callable[[np.ndarray], float],
    xk: np.ndarray,
    dk: np.ndarray,
    a: float = 0.0,
    b: float = 10.0,
    tol: float = 1e-6,
    max_iter: int = 200
) -> float:
    """
    Метод дихотомии (половинного деления) для поиска минимума.
    Использует производную φ'(α) = ∇f(xk + α*dk)·dk.

    Dichotomy method using directional derivative.
    """
    alpha_l = a
    alpha_r = b

    for _ in range(max_iter):
        alpha_mid = (alpha_l + alpha_r) / 2.0

        if abs(alpha_r - alpha_l) < tol:
            return alpha_mid

        # Оцениваем производную по центральной разности
        h = max(tol, abs(alpha_mid) * 1e-4)
        phi_plus = f(xk + (alpha_mid + h) * dk)
        phi_minus = f(xk + (alpha_mid - h) * dk)
        dphi = (phi_plus - phi_minus) / (2.0 * h)

        if dphi < 0:
            alpha_l = alpha_mid  # минимум справа
        else:
            alpha_r = alpha_mid  # минимум слева

    return (alpha_l + alpha_r) / 2.0


def wolfe_line_search(
    f: Callable[[np.ndarray], float],
    grad: Callable[[np.ndarray], np.ndarray],
    xk: np.ndarray,
    dk: np.ndarray,
    alpha_max: float = 10.0,
    c1: float = 1e-4,
    c2: float = 0.9,
    max_iter: int = 50
) -> float:
    """
    Линейный поиск с условиями Вольфе (для L-BFGS).
    Wolfe conditions line search.

    Условие достаточного убывания (Armijo): f(xk + α*dk) ≤ f(xk) + c1*α*∇f(xk)·dk
    Условие кривизны: |∇f(xk + α*dk)·dk| ≤ c2*|∇f(xk)·dk|

    Returns alpha satisfying Wolfe conditions.
    """
    alpha = 1.0
    alpha_l = 0.0
    alpha_r = alpha_max

    fk = f(xk)
    gk = grad(xk)
    dg0 = np.dot(gk, dk)

    if dg0 > 0:
        # Направление не является направлением спуска
        dk = -dk
        dg0 = -dg0

    for _ in range(max_iter):
        x_new = xk + alpha * dk
        f_new = f(x_new)

        # Проверка условия Армихо (достаточное убывание)
        if f_new > fk + c1 * alpha * dg0:
            alpha_r = alpha
            alpha = (alpha_l + alpha_r) / 2.0
            continue

        # Проверка условия кривизны
        g_new = grad(x_new)
        dg_new = np.dot(g_new, dk)

        if abs(dg_new) <= c2 * abs(dg0):
            return alpha

        if dg_new < 0:
            alpha_l = alpha
        else:
            alpha_r = alpha

        if abs(alpha_r - alpha_l) < 1e-8:
            return alpha

        alpha = (alpha_l + alpha_r) / 2.0 if alpha_r < alpha_max else 2.0 * alpha

    return alpha
