# Глава 18. Стратегии сэмплирования: температура, top-k, top-p — на чистом Python.
#
# Берём фиксированное распределение логитов и смотрим, как разные «ручки» меняют
# вероятности выбора следующего токена. Это та математика, что внутри
# sampleNextCharacter из Training.swift (companion-репозиторий).
#
# Запуск:
#     python3 ch18_sampling.py

import math

vocab = ["the", "a", "cat", "dog", "quantum"]
logits = [2.0, 1.5, 1.0, 0.5, -1.0]   # «сырые баллы» от модели


def softmax(xs, temperature=1.0):
    """softmax с температурой: логиты делятся на t перед экспонентой."""
    scaled = [x / temperature for x in xs]
    m = max(scaled)
    e = [math.exp(x - m) for x in scaled]
    s = sum(e)
    return [v / s for v in e]


def rounded(x):
    """Округление «половину — от нуля», как .rounded() в Swift."""
    return math.floor(x + 0.5) if x >= 0 else -math.floor(-x + 0.5)


def show(title, probs):
    print(title)
    for w, p in zip(vocab, probs):
        bar = "█" * rounded(p * 40)
        print(f"  {w:<8} {p:.3f} {bar}")
    print("")


# 1. Температура: <1 заостряет (увереннее), >1 сглаживает (рискованнее).
show("temperature = 1.0 (как есть):", softmax(logits))
show("temperature = 0.5 (осторожно):", softmax(logits, temperature=0.5))
show("temperature = 1.5 (смело):", softmax(logits, temperature=1.5))


def top_k(probs, k):
    """top-k: оставить k самых вероятных, остальным — ноль, и перенормировать."""
    threshold = sorted(probs, reverse=True)[k - 1]   # k-я по величине вероятность
    kept = [p if p >= threshold else 0.0 for p in probs]
    s = sum(kept)
    return [p / s for p in kept]


show("top-k = 2 (только 2 лучших):", top_k(softmax(logits), 2))


def top_p(probs, p):
    """top-p (nucleus): оставить наименьшее множество с суммарной вероятностью >= p."""
    order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)   # по убыванию
    cumulative = 0.0
    keep = set()
    for i in order:
        keep.add(i)
        cumulative += probs[i]
        if cumulative >= p:   # как только накопили p — стоп
            break
    kept = [probs[i] if i in keep else 0.0 for i in range(len(probs))]
    s = sum(kept)
    return [v / s for v in kept]


show("top-p = 0.9 (ядро на 90%):", top_p(softmax(logits), 0.9))
