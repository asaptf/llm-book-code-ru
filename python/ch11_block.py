# Глава 11. Полный блок трансформера (pre-LN, с остаточными связями) — на чистом Python.
#
# Собираем всё из Части III в один блок:
#   h   = x + Attention(LayerNorm(x))      # под-слой 1: «общение» между словами
#   out = h + FFN(LayerNorm(h))            # под-слой 2: «обдумывание» внутри слова
# Остаточные связи (x + ...) дают градиенту течь сквозь десятки таких блоков.
#
# Запуск:
#     python3 ch11_block.py
#
# Боевая версия — в companion-репозитории: mini-gpt/Sources/MiniGPT/GPT.swift

import math

d = 4
eps = 1e-5


# --- сложение векторов (понадобится для остаточных связей) ---
def vadd(a, b):
    return [x + y for x, y in zip(a, b)]


# --- LayerNorm: приводим вектор к нулевому среднему и единичной дисперсии ---
def layer_norm(v):
    mean = sum(v) / len(v)
    var = sum((x - mean) * (x - mean) for x in v) / len(v)
    denom = math.sqrt(var + eps)
    return [(x - mean) / denom for x in v]   # gamma = 1, beta = 0 для простоты


# --- причинное самовнимание (из главы 8), проекции = единичные ---
def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def softmax(xs):
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [v / s for v in e]


def causal_self_attention(X):
    scale = 1.0 / math.sqrt(d)
    result = []
    for i in range(len(X)):
        w = softmax([dot(X[i], X[j]) * scale for j in range(i + 1)])
        o = [0.0] * d
        for j in range(i + 1):
            for k in range(d):
                o[k] += w[j] * X[j][k]
        result.append(o)
    return result


# --- feed-forward (из главы 9) ---
def gelu(x):
    return 0.5 * x * (1 + math.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


def linear(x, W, b):
    return [bias + sum(xi * wi for xi, wi in zip(x, row)) for row, bias in zip(W, b)]


d_ff = 16


def wv(i, j):
    return math.sin(i * 7 + j * 3) * 0.3


W1 = [[wv(i, j) for j in range(d)] for i in range(d_ff)]
W2 = [[wv(i, j) for j in range(d_ff)] for i in range(d)]
b1, b2 = [0.0] * d_ff, [0.0] * d


def ffn(x):
    return linear([gelu(v) for v in linear(x, W1, b1)], W2, b2)


# --- ОДИН БЛОК ТРАНСФОРМЕРА ---
def transformer_block(X):
    attn = causal_self_attention([layer_norm(v) for v in X])   # Attention(LN(x))
    h = [vadd(x, a) for x, a in zip(X, attn)]                  # x + ...  (остаточная связь)
    ff = [ffn(layer_norm(v)) for v in h]                       # FFN(LN(h))
    return [vadd(a, b) for a, b in zip(h, ff)]                 # h + ...  (остаточная связь)


def rounded(x):
    """Округление «половину — от нуля», как .rounded() в Swift."""
    return math.floor(x + 0.5) if x >= 0 else -math.floor(-x + 0.5)


X = [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 0.0]]
print("Вход (3 токена, d=4):")
for i, v in enumerate(X):
    print(f"  токен {i + 1}: {v}")
print("Выход блока (та же форма 3×4, но с учётом контекста):")
for i, v in enumerate(transformer_block(X)):
    print(f"  токен {i + 1}: {[rounded(x * 1000) / 1000 for x in v]}")
