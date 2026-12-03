# Глава 17. Авторегрессионная генерация — игрушечная, на чистом Python.
#
# Настоящая generate() из Training.swift гоняет обученную модель. Чтобы показать
# саму ПЕТЛЮ генерации запускаемо, заменим модель простейшей биграммной статистикой:
# по последнему символу берём распределение следующего из частот в тексте,
# сэмплируем с температурой, дописываем, повторяем. Петля — ровно как в generate().
#
# Запуск:
#     python3 ch17_generate.py

import math

MASK64 = (1 << 64) - 1


class SplitMix64:
    """Сид-генератор (SplitMix64), чтобы вывод был воспроизводимым между запусками.
    Тот же генератор, что в Swift-версии, поэтому и текст получится тот же."""

    def __init__(self, seed):
        self.state = seed

    def next(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)

    def random(self):
        """Число из [0, 1): 53 младших бита × 2^-53 — так же, как Double.random(in:) в Swift."""
        return (self.next() & ((1 << 53) - 1)) * 2.0 ** -53


rng = SplitMix64(seed=7)

text = ("to be or not to be that is the question\n"
        "whether tis nobler in the mind to suffer")

# Биграммы: для каждого символа — счётчики того, какой символ шёл следующим.
counts = {}
for a, b in zip(text, text[1:]):
    counts.setdefault(a, {})
    counts[a][b] = counts[a].get(b, 0) + 1


def sample_next(after, temperature):
    """Сэмплируем следующий символ: логиты = log(счётчик), делим на температуру,
    softmax, тянем из категориального распределения. (То же, что sampleNextCharacter.)"""
    nxt = counts.get(after)
    if not nxt:
        return None
    items = sorted(nxt.items())   # сортируем по символу — порядок не зависит от словаря
    scores = [math.log(n) / temperature for _, n in items]
    m = max(scores)
    probs = [math.exp(s - m) for s in scores]
    total = sum(probs)
    probs = [p / total for p in probs]
    r = rng.random()
    cumulative = 0.0
    for (ch, _), p in zip(items, probs):
        cumulative += p
        if r < cumulative:
            return ch
    return items[-1][0]


def generate(start, length, temperature):
    """Петля авторегрессии: дописываем по одному символу."""
    out, cur = [start], start
    for _ in range(length):
        nxt = sample_next(cur, temperature)
        if nxt is None:
            break
        out.append(nxt)
        cur = nxt
    return "".join(out)


print("Та же петля, что в generate(): сэмпл → дописать → повторить.")
print(f"temp 0.5 (осторожно): {generate('t', 50, 0.5)}")
print(f"temp 1.0 (как есть):  {generate('t', 50, 1.0)}")
print("\n(Биграммы видят лишь 1 символ назад — отсюда бессвязность. Трансформер видит весь контекст.)")
