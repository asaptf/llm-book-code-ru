// Глава 17. Авторегрессионная генерация — игрушечная, на чистом Swift (без MLX).
//
// Настоящая generate() из Training.swift гоняет обученную модель. Чтобы показать
// саму ПЕТЛЮ генерации запускаемо, заменим модель простейшей биграммной статистикой:
// по последнему символу берём распределение следующего из частот в тексте,
// сэмплируем с температурой, дописываем, повторяем. Петля — ровно как в generate().
//
// Запуск:
//     swift ch17_generate.swift

import Foundation

// Сид-генератор (SplitMix64), чтобы вывод был воспроизводимым между запусками.
struct SplitMix64: RandomNumberGenerator {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
}
var rng = SplitMix64(seed: 7)

let text = """
to be or not to be that is the question
whether tis nobler in the mind to suffer
"""

// Биграммы: для каждого символа — счётчики того, какой символ шёл следующим.
var counts: [Character: [Character: Int]] = [:]
let chars = Array(text)
for i in 0 ..< (chars.count - 1) {
    counts[chars[i], default: [:]][chars[i + 1], default: 0] += 1
}

// Сэмплируем следующий символ: логиты = log(счётчик), делим на температуру,
// softmax, тянем из категориального распределения. (То же, что sampleNextCharacter.)
func sampleNext(after c: Character, temperature: Double) -> Character? {
    guard let next = counts[c], !next.isEmpty else { return nil }
    // Сортируем по символу: иначе порядок обхода словаря случаен между запусками
    // (Swift рандомизирует хеш), и вывод был бы невоспроизводимым.
    let items = next.sorted { $0.key < $1.key }
    let scores = items.map { log(Double($0.value)) / temperature }
    let m = scores.max()!
    var probs = scores.map { exp($0 - m) }
    let sum = probs.reduce(0, +)
    probs = probs.map { $0 / sum }
    let r = Double.random(in: 0 ..< 1, using: &rng)
    var cumulative = 0.0
    for (idx, p) in probs.enumerated() {
        cumulative += p
        if r < cumulative { return items[idx].key }
    }
    return items.last?.key
}

// Петля авторегрессии: дописываем по одному символу.
func generate(start: Character, length: Int, temperature: Double) -> String {
    var out = [start], cur = start
    for _ in 0 ..< length {
        guard let nxt = sampleNext(after: cur, temperature: temperature) else { break }
        out.append(nxt)
        cur = nxt
    }
    return String(out)
}

print("Та же петля, что в generate(): сэмпл → дописать → повторить.")
print("temp 0.5 (осторожно): \(generate(start: "t", length: 50, temperature: 0.5))")
print("temp 1.0 (как есть):  \(generate(start: "t", length: 50, temperature: 1.0))")
print("\n(Биграммы видят лишь 1 символ назад — отсюда бессвязность. Трансформер видит весь контекст.)")
