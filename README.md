# mmolab3

Методы многомерной оптимизации / Multidimensional Optimization Methods

Лабораторная работа №3 по курсу "Методы оптимизации" МГТУ им. Баумана.

## Реализованные алгоритмы / Implemented Algorithms

| Метод | Тип |
|-------|-----|
| Наискорейший градиентный спуск (Steepest Descent) | 1-й порядок |
| Флетчер-Ривз (Fletcher-Reeves) | Сопряжённые градиенты |
| Полак-Рибьер (Polak-Ribière) | Сопряжённые градиенты |
| DFP (Davidon-Fletcher-Powell) | Квазиньютоновский |
| BFGS | Квазиньютоновский |
| L-BFGS | Квазиньютоновский (limited memory) |

## Структура проекта

```
mmolab3/
├── rosenbrock.py      # Функция Розенброка + аналитический градиент
├── line_search.py     # Золотое сечение + условия Вольфе
├── methods.py         # 6 алгоритмов оптимизации
├── utils.py           # Визуализация + анализ результатов
└── main.py            # Главная программа (вариант 2)
```

## Запуск

```bash
pip install numpy matplotlib
python main.py
```

## Вариант / Variant

Вариант 2: a=150, b=2, f₀=100, n=3

## Результаты / Results

| Method | Iter | f(x*) | Time |
|--------|------|-------|------|
| Steepest Descent | 2000 | 100.0024 | 217ms |
| Fletcher-Reeves | 2000 | diverged | 218ms |
| Polak-Ribière | 2000 | 100.0017 | 217ms |
| DFP | 208 | 100.0000000000 | 25ms |
| BFGS | 346 | 100.0000000000 | 42ms |
| **L-BFGS** | **31** | **100.0000000000** | **1ms** |
