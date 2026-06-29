// Глава 3. Токенизация с нуля — на чистом Swift.
//
// Самый простой токенизатор: символьный. Строим словарь из уникальных символов
// текста и учимся кодировать текст в числа и обратно. Реальные модели добавляют
// сверху BPE-слияния (см. companion-репозиторий, mini-gpt/Sources/MiniGPT/Corpus.swift),
// но идея «текст ↔ список номеров» — ровно эта.
//
// Запуск:
//     swift ch03_tokenize.swift

import Foundation

let text = "Токенизация — это просто."

// 1. Словарь: уникальные символы текста, отсортированные для воспроизводимости.
let chars = Array(Set(text)).sorted()

// 2. Две таблицы соответствий: символ -> номер и номер -> символ.
var stoi: [Character: Int] = [:]   // string-to-index
var itos: [Int: Character] = [:]   // index-to-string
for (i, c) in chars.enumerated() {
    stoi[c] = i
    itos[i] = c
}

// 3. encode: текст -> список token id. decode: обратно.
func encode(_ s: String) -> [Int] { s.map { stoi[$0]! } }
func decode(_ ids: [Int]) -> String { String(ids.map { itos[$0]! }) }

let ids = encode(text)

print("Исходный текст: \(text)")
print("Размер словаря: \(chars.count) символов")
print("Символов в тексте: \(text.count), токенов: \(ids.count)")
print("Токены (id): \(ids)")
print(String(repeating: "-", count: 40))

// Покажем соответствие первых символов их номерам.
for c in chars.prefix(8) {
    print("  '\(c)' → \(stoi[c]!)")
}

print(String(repeating: "-", count: 40))
// Проверяем обратимость: список id -> исходный текст без потерь.
let restored = decode(ids)
print("Восстановлено: \(restored)")
assert(restored == text, "Токенизация должна быть обратимой!")
print("Обратимость подтверждена ✓")
