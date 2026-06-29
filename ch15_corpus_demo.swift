// Глава 15. Логика данных и токенизатора из mini-gpt — без MLX, чтобы запустить.
//
// Это упрощённая, самодостаточная версия Corpus.swift из companion-репозитория:
// словарь → кодирование → train/val split → батч (x, y), где y — это x со сдвигом
// на одну позицию (для каждой позиции y хранит «следующий символ»).
// Боевая версия (с MLX-тензорами) — mini-gpt/Sources/MiniGPT/Corpus.swift.
//
// Запуск:
//     swift ch15_corpus_demo.swift

import Foundation

let text = "привет, мир! привет, GPT!"

// 1. Словарь = уникальные символы, отсортированы (детерминизм между запусками).
let itos = Array(Set(text)).sorted()
var stoi = [Character: Int]()
for (i, c) in itos.enumerated() { stoi[c] = i }

func encode(_ s: String) -> [Int] { s.compactMap { stoi[$0] } }
func decode(_ ids: [Int]) -> String { String(ids.map { itos[$0] }) }

let data = encode(text)
print("Текст: \(text)")
print("Размер словаря: \(itos.count) символов")
print("Закодировано в \(data.count) токенов")

// 2. train/val split — первые 90% на обучение, хвост на валидацию.
let splitPoint = Int(Double(data.count) * 0.9)
let trainData = Array(data[..<splitPoint])
let valData = Array(data[splitPoint...])
print("train/val: \(trainData.count) / \(valData.count)")

// 3. Один обучающий пример: x = окно, y = то же окно, сдвинутое на 1 символ.
let blockSize = 8
let i = 0   // фиксируем старт для воспроизводимого вывода (в обучении он случайный)
let x = Array(trainData[i ..< i + blockSize])
let y = Array(trainData[(i + 1) ..< (i + 1 + blockSize)])
print("\nx (контекст): \(x)  → \"\(decode(x))\"")
print("y (цель):     \(y)  → \"\(decode(y))\"")

// Одно окно из blockSize символов = blockSize примеров «контекст → следующий символ»:
print("\nЧему учимся на этом окне:")
for t in 0 ..< blockSize {
    let ctx = decode(Array(x[0 ... t]))
    let next = decode([y[t]])
    print("  \"\(ctx)\" → '\(next)'")
}
