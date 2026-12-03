# Глава 9. Feed-forward сеть (FFN) трансформера — на чистом Python.
#
# FFN обрабатывает КАЖДЫЙ токен по отдельности: расширяет его вектор (обычно ×4),
# пропускает через нелинейность GELU и сжимает обратно. Именно здесь, как считают,
# хранится львиная доля «знаний» модели.
#
# Запуск:
#     python3 ch09_ffn.py
#
# Боевая версия — в companion-репозитории: mini-gpt/Sources/MiniGPT/GPT.swift

import math


def gelu(x):
    """GELU — гладкая активация (приближение через tanh), как в GPT.
    Похожа на ReLU, но без излома: отрицательные значения гасятся плавно."""
    return 0.5 * x * (1.0 + math.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


def linear(x, W, b):
    """Линейный слой: y_i = (строка W_i · x) + b_i. Размер выхода = число строк W."""
    return [bias + sum(xi * wi for xi, wi in zip(x, row)) for row, bias in zip(W, b)]


d_model = 4   # размерность вектора токена
d_ff = 16     # «расширенная» внутренняя размерность (×4)


def w(i, j):
    """Веса заполняем детерминированной формулой (вместо случайных) — для воспроизводимости."""
    return math.sin(i * 7 + j * 3) * 0.3


W1 = [[w(i, j) for j in range(d_model)] for i in range(d_ff)]   # d_ff × d_model
b1 = [0.0] * d_ff
W2 = [[w(i, j) for j in range(d_ff)] for i in range(d_model)]   # d_model × d_ff
b2 = [0.0] * d_model


def ffn(x):
    """FFN(x) = W2 · GELU(W1·x + b1) + b2"""
    hidden = [gelu(v) for v in linear(x, W1, b1)]   # расширили до d_ff и применили GELU
    return linear(hidden, W2, b2)                   # сжали обратно до d_model


def rounded(x):
    """Округление «половину — от нуля», как .rounded() в Swift."""
    return math.floor(x + 0.5) if x >= 0 else -math.floor(-x + 0.5)


# Покажем форму активации GELU.
print("GELU гасит отрицательные плавно:")
for x in [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]:
    print(f"  gelu({x:+.1f}) = {gelu(x):+.3f}")

x = [1.0, 0.5, -0.5, 2.0]
print(f"\nВход FFN:  {x}")
print(f"Выход FFN: {[rounded(v * 1000) / 1000 for v in ffn(x)]}")
