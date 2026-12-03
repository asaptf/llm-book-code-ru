# Глава 20. Водяной знак в выборе токенов: как его поставить и как заметить.
#
# Схема Kirchenbauer et al. (2023). По секретному ключу и предыдущему токену словарь
# делится на «зелёную» и «красную» половины. Перед softmax к логитам зелёных токенов
# прибавляют δ, и они выпадают чаще. Детектор с тем же ключом считает зелёные токены:
# в тексте без метки их около половины, в тексте с меткой заметно больше.
#
# Вместо обученной модели — условная: логиты для каждой пары (предыдущий токен,
# следующий) берутся из детерминированного генератора. Читать её «текст» не нужно,
# важны только номера токенов. В статье словарь делят ровно пополам; здесь для простоты
# по ключу подбрасывают монетку за каждый токен, и зелёных выходит около половины. Всё воспроизводимо, без сети.
#
# Запуск:
#     python3 ch20_watermark.py

import math

M64 = (1 << 64) - 1


def mix(x):
    """Перемешивание битов (финализатор SplitMix64): одно число на входе — «случайное» на выходе."""
    z = (x + 0x9E3779B97F4A7C15) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def unit(x):
    return (mix(x) >> 11) / 9_007_199_254_740_992.0   # [0, 1)


def pair(a, b, salt):
    return ((a * 1_000_003) & M64) ^ ((b * 0x9E3779B1) & M64) ^ salt


vocab = 1000          # размер словаря
delta = 2.0           # насколько поднимаем логиты зелёных токенов
key = 2023            # секретный ключ метки


def is_green(prev, token):
    """Зелёный ли токен после prev? Решает ключ: для каждой пары — своя «монетка»."""
    return (mix(pair(prev, token, key)) & 1) == 1


def logits(prev, confident):
    """Условная модель. В «уверенном» режиме у каждого контекста есть фаворит с огромным
    логитом — как после «Кошка села на…», где почти всегда идёт «коврик»."""
    favorite = mix((prev + 777) & M64) % vocab
    out = []
    for i in range(vocab):
        z = 4.0 * unit(pair(prev, i, 0xABCDEF))
        if confident and i == favorite:
            z += 12.0
        out.append(z)
    return out


class Rng:
    def __init__(self, state):
        self.state = state

    def next(self):
        self.state = (self.state + 1) & M64
        return unit(self.state)


def generate(length, watermark, confident, seed):
    rng = Rng(seed)
    tokens = [0]                                       # токен начала текста
    for _ in range(length):
        prev = tokens[-1]
        z = logits(prev, confident)
        if watermark:
            for i in range(vocab):
                if is_green(prev, i):
                    z[i] += delta
        m = max(z)
        e = [math.exp(v - m) for v in z]
        s = 0.0
        for v in e:
            s += v
        r = rng.next() * s                             # точка на полоске длины s
        cumulative = 0.0
        pick = vocab - 1
        for i in range(vocab):
            cumulative += e[i]
            if r < cumulative:
                pick = i
                break
        tokens.append(pick)
    return tokens


def paraphrase(tokens, share, seed):
    """«Пересказ»: каждый токен с вероятностью share заменяем случайным."""
    rng = Rng(seed)
    out = []
    for t, tok in enumerate(tokens):
        if t > 0 and rng.next() < share:
            out.append(int(rng.next() * vocab))
        else:
            out.append(tok)
    return out


def detect(tokens):
    """Детектор: сколько токенов зелёные и насколько это больше ожидаемой половины."""
    green = sum(1 for t in range(1, len(tokens)) if is_green(tokens[t - 1], tokens[t]))
    n = len(tokens) - 1
    z = (green - 0.5 * n) / (0.5 * math.sqrt(n))
    return n, green, z


samples = [
    (generate(200, True, False, 1), "с меткой"),
    (generate(25, False, False, 2), "без метки"),
    (generate(25, True, False, 3), "с меткой, но короткий"),
    (paraphrase(generate(200, True, False, 4), 0.3, 40), "с меткой, 30% токенов заменено"),
    (generate(200, False, False, 5), "без метки"),
    (generate(200, True, True, 6), "с меткой, но модель почти всегда уверена"),
]

print("Шесть образцов. В каких стоит метка? Порог детектора: z > 4.\n")
print("  образец  токенов  зелёных  ожидалось без метки      z   вердикт")
for k, (tokens, _) in enumerate(samples):
    n, green, z = detect(tokens)
    verdict = "метка" if z > 4 else "не видно"
    print(f"  {k + 1:5d}  {n:8d}  {green:7d}  {0.5 * n:15.1f}  {z:13.1f}   " + verdict)
print("\nОтветы:")
for k, (_, answer) in enumerate(samples):
    print(f"  {k + 1} — {answer}")
