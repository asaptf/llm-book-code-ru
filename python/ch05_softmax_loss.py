# Глава 5. Softmax, кросс-энтропия и перплексия — на чистом Python.
#
# Показываем весь «выходной» механизм языковой модели на одном шаге предсказания:
# логиты -> softmax -> вероятности -> потеря -> перплексия.
#
# Запуск:
#     python3 ch05_softmax_loss.py

import math

# Логиты — «сырые баллы», которые выдала бы сеть для четырёх кандидатов.
# Список пар (а не словарь), чтобы было видно: порядок важен при выводе.
logits = [("коврик", 2.1), ("диван", 0.8), ("стол", -0.5), ("окно", 0.1)]


def softmax(scores):
    """Превращает логиты в вероятности. Вычитаем максимум для устойчивости."""
    m = max(s for _, s in scores)
    exps = [(w, math.exp(s - m)) for w, s in scores]   # шаг 1: экспонента
    Z = sum(e for _, e in exps)                        # нормировочная сумма
    return [(w, e / Z) for w, e in exps]               # шаг 2: деление на сумму


def rounded(x):
    """Округление «половину — от нуля», как .rounded() в Swift (round() в Python — банковское)."""
    return math.floor(x + 0.5) if x >= 0 else -math.floor(-x + 0.5)


def f(x, d=3):
    return f"{x:.{d}f}"


probs = softmax(logits)

print("Вероятности после softmax (в сумме = 1):")
for w, p in sorted(probs, key=lambda pair: pair[1], reverse=True):
    bar = "█" * rounded(p * 30)
    print(f"  {w}\t{f(p)}  {bar}")
total = sum(p for _, p in probs)
print(f"  (проверка суммы: {f(total)})")

# В обучающем тексте на самом деле стояло слово "коврик" — это правильный ответ.
true_token = "коврик"
p_true = dict(probs)[true_token]
loss = -math.log(p_true)   # кросс-энтропия одного шага
ppl = math.exp(loss)       # перплексия одного шага

print(f"\nПравильный токен: {true_token}")
print(f"Потеря  -log(p): {f(loss)}")
print(f"Перплексия e^loss: {f(ppl, 2)}  (≈ между столькими вариантами модель мечется)")

p_stol = dict(probs)["стол"]
print(f"\nЕсли бы верным был 'стол': потеря {f(-math.log(p_stol))} — штраф намного больше.")
