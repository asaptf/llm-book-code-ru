# Глава 15. Логика данных и токенизатора из mini-gpt — на чистом Python.
#
# Это упрощённая, самодостаточная версия Corpus.swift из companion-репозитория:
# словарь → кодирование → train/val split → батч (x, y), где y — это x со сдвигом
# на одну позицию (для каждой позиции y хранит «следующий символ»).
# Боевая версия (с MLX-тензорами) — mini-gpt/Sources/MiniGPT/Corpus.swift.
#
# Запуск:
#     python3 ch15_corpus_demo.py

text = "привет, мир! привет, GPT!"

# 1. Словарь = уникальные символы, отсортированы (детерминизм между запусками).
itos = sorted(set(text))
stoi = {c: i for i, c in enumerate(itos)}


def encode(s):
    return [stoi[c] for c in s if c in stoi]


def decode(ids):
    return "".join(itos[i] for i in ids)


data = encode(text)
print(f"Текст: {text}")
print(f"Размер словаря: {len(itos)} символов")
print(f"Закодировано в {len(data)} токенов")

# 2. train/val split — первые 90% на обучение, хвост на валидацию.
split_point = int(len(data) * 0.9)
train_data = data[:split_point]
val_data = data[split_point:]
print(f"train/val: {len(train_data)} / {len(val_data)}")

# 3. Один обучающий пример: x = окно, y = то же окно, сдвинутое на 1 символ.
block_size = 8
i = 0   # фиксируем старт для воспроизводимого вывода (в обучении он случайный)
x = train_data[i:i + block_size]
y = train_data[i + 1:i + 1 + block_size]
print(f'\nx (контекст): {x}  → "{decode(x)}"')
print(f'y (цель):     {y}  → "{decode(y)}"')

# Одно окно из block_size символов = block_size примеров «контекст → следующий символ»:
print("\nЧему учимся на этом окне:")
for t in range(block_size):
    ctx = decode(x[:t + 1])
    nxt = decode([y[t]])
    print(f"  \"{ctx}\" → '{nxt}'")
