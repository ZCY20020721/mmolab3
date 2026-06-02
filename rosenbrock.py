"""
Функция Розенброка и её аналитический градиент.
Rosenbrock function and its analytical gradient.

Вариант 2: a=150, b=2, f0=100, n=3
f(x) = Σ_{i=1}^{n-1} [a*(x_i^2 - x_{i+1})^2 + b*(x_i - 1)^2] + f0

Глобальный минимум: x* = (1, 1, ..., 1), f(x*) = f0
"""

import numpy as np


class Rosenbrock:
    """Обобщённая функция Розенброка / Generalized Rosenbrock function."""

    def __init__(self, a: float = 150.0, b: float = 2.0, f0: float = 100.0, n: int = 3):
        self.a = a
        self.b = b
        self.f0 = f0
        self.n = n

    def f(self, x: np.ndarray) -> float:
        """Значение функции / Function value."""
        x = np.asarray(x, dtype=float)
        s = 0.0
        for i in range(self.n - 1):
            s += self.a * (x[i]**2 - x[i+1])**2 + self.b * (x[i] - 1)**2
        return s + self.f0

    def grad(self, x: np.ndarray) -> np.ndarray:
        """Аналитический градиент / Analytical gradient."""
        x = np.asarray(x, dtype=float)
        g = np.zeros(self.n)
        n = self.n
        a = self.a
        b = self.b

        for i in range(n):
            if i == 0:
                # ∂f/∂x₀ = 4a*x₀*(x₀² - x₁) + 2b*(x₀ - 1)
                g[i] = 4.0 * a * x[i] * (x[i]**2 - x[i+1]) + 2.0 * b * (x[i] - 1.0)
            elif i == n - 1:
                # ∂f/∂x_{n-1} = -2a*(x_{n-2}² - x_{n-1})
                g[i] = -2.0 * a * (x[i-1]**2 - x[i])
            else:
                # ∂f/∂x_i = -2a*(x_{i-1}² - x_i) + 4a*x_i*(x_i² - x_{i+1}) + 2b*(x_i - 1)
                g[i] = (-2.0 * a * (x[i-1]**2 - x[i])
                        + 4.0 * a * x[i] * (x[i]**2 - x[i+1])
                        + 2.0 * b * (x[i] - 1.0))
        return g

    def hessian(self, x: np.ndarray) -> np.ndarray:
        """Гессиан функции Розенброка (аналитически) / Hessian matrix."""
        x = np.asarray(x, dtype=float)
        H = np.zeros((self.n, self.n))
        n = self.n
        a = self.a
        b = self.b

        for i in range(n):
            if i == 0:
                H[i, i] = 4*a*(3*x[i]**2 - x[i+1]) + 2*b
                H[i, i+1] = -4*a*x[i]
            elif i == n - 1:
                H[i, i-1] = -4*a*x[i-1]
                H[i, i] = 2*a
            else:
                H[i, i-1] = -4*a*x[i-1]
                H[i, i] = 4*a*(3*x[i]**2 - x[i+1]) + 2*a + 2*b
                H[i, i+1] = -4*a*x[i]

        return H

    @property
    def global_minimum(self) -> np.ndarray:
        """Глобальный минимум: x* = (1, 1, ..., 1)"""
        return np.ones(self.n)

    @property
    def global_min_value(self) -> float:
        """Значение в глобальном минимуме: f(x*) = f0"""
        return self.f0
