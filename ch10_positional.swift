// Глава 10. Позиционное кодирование (синусоидальное) — на чистом Swift.
//
// Каждой позиции в тексте даём уникальный вектор-«подпись» из синусов и косинусов
// разной частоты. Его прибавляют к эмбеддингу слова — и модель начинает «чувствовать»
// порядок слов. Покажем, что коды уникальны, а сходство убывает с расстоянием.
//
// Запуск:
//     swift ch10_positional.swift

import Foundation

// PE(pos, 2i)   = sin(pos / 10000^(2i/d))
// PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
func positionalEncoding(_ pos: Int, _ d: Int) -> [Double] {
    var pe = [Double](repeating: 0.0, count: d)
    for i in 0..<(d / 2) {
        let freq = 1.0 / pow(10000.0, Double(2 * i) / Double(d))
        pe[2 * i]     = sin(Double(pos) * freq)   // чётные измерения — синус
        pe[2 * i + 1] = cos(Double(pos) * freq)   // нечётные — косинус
    }
    return pe
}

func cosSim(_ a: [Double], _ b: [Double]) -> Double {
    let dot = zip(a, b).reduce(0.0) { $0 + $1.0 * $1.1 }
    let na = sqrt(a.reduce(0.0) { $0 + $1 * $1 })
    let nb = sqrt(b.reduce(0.0) { $0 + $1 * $1 })
    return dot / (na * nb)
}

// 1. Уникальность: печатаем коды первых позиций при маленькой d = 8 (чтобы помещались).
print("Код каждой позиции уникален (d = 8):")
for pos in 0..<6 {
    let pe = positionalEncoding(pos, 8).map { String(format: "%+.2f", $0) }
    print("  поз \(pos): [\(pe.joined(separator: ", "))]")
}

// 2. Близость: при реалистичной размерности d = 64 сходство плавно убывает с расстоянием.
let d = 64
print("\nСходство позиции 0 с остальными (d = \(d)) — убывает с расстоянием:")
let p0 = positionalEncoding(0, d)
for pos in 1..<6 {
    let sim = cosSim(p0, positionalEncoding(pos, d))
    print("  поз 0 ↔ поз \(pos): \(String(format: "%.3f", sim))")
}
