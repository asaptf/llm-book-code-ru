# Глава 18. Почему нейросети считают на видеокартах (версия на Python).
#
# 1) Сколько арифметики в одном токене и сколько в одном умножении матриц.
# 2) Одно и то же умножение матриц: циклами на чистом Python, через NumPy
#    (оптимизированная библиотека для CPU) и на GPU через MLX, если они установлены.
# 3) Скорость памяти и что она значит для скорости генерации.
#
# Чистый Python до GPU не дотягивается, поэтому NumPy и MLX здесь необязательны:
# без них программа покажет циклы и замер памяти на CPU. Части 2 и 3 меряют
# ваш компьютер, поэтому числа у вас будут свои. Swift-версия умеет больше:
# в ней есть своё ядро для GPU на Metal.
#
# Запуск:
#     python3 ch18_gpu.py
# С библиотеками (по желанию):
#     pip install numpy mlx

import time

params = 7_000_000_000.0          # открытая модель на 7 млрд параметров
flops_per_token = 2 * params      # каждый вес: одно умножение и одно сложение
print("1) Сколько арифметики:")
print(f"  один токен через модель на 7 млрд параметров ≈ {flops_per_token / 1e9:.0f} млрд операций")
n = 1024
print(f"  умножение двух матриц {n}×{n}: {n * n} клеток результата,")
print(f"  в каждой {n} умножений и {n} сложений, всего ≈ {2 * n ** 3 / 1e9:.2f} млрд операций")
print("  клетки не зависят друг от друга: их можно считать одновременно")


def matrix(n, seed):
    # Детерминированные значения от -0.5 до 0.5, без генератора случайных чисел.
    return [((i * seed + 3) % 17) / 16 - 0.5 for i in range(n * n)]


def matmul_loops(a, b, n):
    # Три вложенных цикла — так умножение матриц записывают в учебнике.
    c = [0.0] * (n * n)
    for i in range(n):                # строка результата
        for j in range(n):            # столбец результата
            s = 0.0
            for k in range(n):
                s += a[i * n + k] * b[k * n + j]
            c[i * n + j] = s
    return c


def gflops(n, t):
    return 2 * n ** 3 / t / 1e9


def best_of(times, body):
    best = float("inf")
    for _ in range(times):
        start = time.perf_counter()
        body()
        best = min(best, time.perf_counter() - start)
    return best


print("\n2) Одно умножение матриц, разные способы")
small = 128                           # чистый Python медленный, матрица поменьше
a1, b1 = matrix(small, 5), matrix(small, 11)
t_loops = best_of(1, lambda: matmul_loops(a1, b1, small))
loops = gflops(small, t_loops)
print(f"  циклы на Python, одно ядро CPU ({small}×{small}):  {loops:.3f} GFLOP/s")

big = 2048
try:
    import numpy as np
    a2 = np.array(matrix(big, 5), dtype=np.float32).reshape(big, big)
    b2 = np.array(matrix(big, 11), dtype=np.float32).reshape(big, big)
    a2 @ b2                           # прогрев
    t_np = best_of(3, lambda: a2 @ b2)
    print(f"  NumPy, CPU ({big}×{big}):  {gflops(big, t_np):.1f} GFLOP/s"
          f" (в {gflops(big, t_np) / loops:.0f} раз быстрее циклов)")
except ImportError:
    print("  NumPy не установлен (pip install numpy) — пропускаем")

mx = None
try:
    import mlx.core as mx
    ga = mx.array(matrix(big, 5)).reshape(big, big)
    gb = mx.array(matrix(big, 11)).reshape(big, big)
    mx.eval(ga @ gb)                  # прогрев; MLX ленив, eval запускает расчёт
    t_mx = best_of(3, lambda: mx.eval(ga @ gb))
    print(f"  MLX, {mx.default_device()} ({big}×{big}):  {gflops(big, t_mx):.1f} GFLOP/s"
          f" (в {gflops(big, t_mx) / loops:.0f} раз быстрее циклов)")
except ImportError:
    print("  MLX не установлен (pip install mlx) — пропускаем GPU")

print("\n3) Память")
if mx is not None:
    data = mx.zeros((256 * 1024 * 1024,), dtype=mx.float32)   # 1 ГиБ
    mx.eval(data)
    t_read = best_of(5, lambda: mx.eval(mx.sum(data)))
    bandwidth = 1024 ** 3 / t_read / 1e9
    print(f"  {mx.default_device()} читает из памяти ≈ {bandwidth:.0f} ГБ/с")
    # На каждый новый токен модель читает все веса. Для одного запроса к плотной модели
    # потолок скорости генерации — пропускная способность памяти, делённая на размер весов.
    for name, bytes_per_param in [("fp16", 2.0), ("int4", 0.5)]:
        model_gb = params * bytes_per_param / 1e9
        print(f"  7 млрд параметров в {name}: {model_gb:.1f} ГБ весов →"
              f" не больше {bandwidth / model_gb:.0f} токенов/с")
else:
    buf = bytearray(b"\x01") * (256 * 1024 * 1024)             # 256 МиБ ненулевых байтов
    t_copy = best_of(5, lambda: bytes(buf))
    bandwidth = 2 * len(buf) / t_copy / 1e9                    # прочитать + записать
    print(f"  одно ядро CPU копирует ≈ {bandwidth:.0f} ГБ/с (чтение и запись вместе)")
    print("  потолок токенов/с по памяти GPU считает Swift-версия или эта же программа с MLX")
