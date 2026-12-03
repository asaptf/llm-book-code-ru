# Глава 3. Токенизация с нуля — на чистом Python.
#
# Самый простой токенизатор: символьный. Строим словарь из уникальных символов
# текста и учимся кодировать текст в числа и обратно. Реальные модели добавляют
# сверху BPE-слияния (см. companion-репозиторий, mini-gpt/Sources/MiniGPT/Corpus.swift),
# но идея «текст ↔ список номеров» — ровно эта.
#
# Запуск:
#     python3 ch03_tokenize.py

text = "Токенизация — это просто."

# 1. Словарь: уникальные символы текста, отсортированные для воспроизводимости.
chars = sorted(set(text))

# 2. Две таблицы соответствий: символ -> номер и номер -> символ.
stoi = {c: i for i, c in enumerate(chars)}   # string-to-index
itos = {i: c for i, c in enumerate(chars)}   # index-to-string


# 3. encode: текст -> список token id. decode: обратно.
def encode(s):
    return [stoi[c] for c in s]


def decode(ids):
    return "".join(itos[i] for i in ids)


ids = encode(text)

print(f"Исходный текст: {text}")
print(f"Размер словаря: {len(chars)} символов")
print(f"Символов в тексте: {len(text)}, токенов: {len(ids)}")
print(f"Токены (id): {ids}")
print("-" * 40)

# Покажем соответствие первых символов их номерам.
for c in chars[:8]:
    print(f"  '{c}' → {stoi[c]}")

print("-" * 40)
# Проверяем обратимость: список id -> исходный текст без потерь.
restored = decode(ids)
print(f"Восстановлено: {restored}")
assert restored == text, "Токенизация должна быть обратимой!"
print("Обратимость подтверждена ✓")
