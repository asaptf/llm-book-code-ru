# Глава 10. Позиционное кодирование (синусоидальное) — на чистом Python.
#
# Каждой позиции в тексте даём уникальный вектор-«подпись» из синусов и косинусов
# разной частоты. Его прибавляют к эмбеддингу слова — и модель начинает «чувствовать»
# порядок слов. Покажем, что коды уникальны, а сходство убывает с расстоянием.
#
# Запуск:
#     python3 ch10_positional.py

import math


def positional_encoding(pos, d):
    """PE(pos, 2i)   = sin(pos / 10000^(2i/d))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d))"""
    pe = [0.0] * d
    for i in range(d // 2):
        freq = 1.0 / math.pow(10000.0, (2 * i) / d)
        pe[2 * i] = math.sin(pos * freq)       # чётные измерения — синус
        pe[2 * i + 1] = math.cos(pos * freq)   # нечётные — косинус
    return pe


def cos_sim(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb)


# 1. Уникальность: печатаем коды первых позиций при маленькой d = 8 (чтобы помещались).
print("Код каждой позиции уникален (d = 8):")
for pos in range(6):
    pe = [f"{v:+.2f}" for v in positional_encoding(pos, 8)]
    print(f"  поз {pos}: [{', '.join(pe)}]")

# 2. Близость: при реалистичной размерности d = 64 сходство плавно убывает с расстоянием.
d = 64
print(f"\nСходство позиции 0 с остальными (d = {d}) — убывает с расстоянием:")
p0 = positional_encoding(0, d)
for pos in range(1, 6):
    sim = cos_sim(p0, positional_encoding(pos, d))
    print(f"  поз 0 ↔ поз {pos}: {sim:.3f}")
