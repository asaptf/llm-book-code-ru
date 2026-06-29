// Глава 18. Стратегии сэмплирования: температура, top-k, top-p — на чистом Swift.
//
// Берём фиксированное распределение логитов и смотрим, как разные «ручки» меняют
// вероятности выбора следующего токена. Это та математика, что внутри
// sampleNextCharacter из Training.swift (companion-репозиторий).
//
// Запуск:
//     swift ch18_sampling.swift

import Foundation

let vocab = ["the", "a", "cat", "dog", "quantum"]
let logits: [Double] = [2.0, 1.5, 1.0, 0.5, -1.0]   // «сырые баллы» от модели

// softmax с температурой: логиты делятся на t перед экспонентой.
func softmax(_ xs: [Double], temperature t: Double = 1.0) -> [Double] {
    let scaled = xs.map { $0 / t }
    let m = scaled.max()!
    let e = scaled.map { exp($0 - m) }
    let s = e.reduce(0, +)
    return e.map { $0 / s }
}

func show(_ title: String, _ probs: [Double]) {
    print(title)
    for (w, p) in zip(vocab, probs) {
        let name = w.padding(toLength: 8, withPad: " ", startingAt: 0)
        let bar = String(repeating: "█", count: Int((p * 40).rounded()))
        print("  \(name) \(String(format: "%.3f", p)) \(bar)")
    }
    print("")
}

// 1. Температура: <1 заостряет (увереннее), >1 сглаживает (рискованнее).
show("temperature = 1.0 (как есть):", softmax(logits))
show("temperature = 0.5 (осторожно):", softmax(logits, temperature: 0.5))
show("temperature = 1.5 (смело):", softmax(logits, temperature: 1.5))

// 2. top-k: оставить k самых вероятных, остальным — ноль, и перенормировать.
func topK(_ probs: [Double], _ k: Int) -> [Double] {
    let threshold = probs.sorted(by: >)[k - 1]   // k-я по величине вероятность
    let kept = probs.map { $0 >= threshold ? $0 : 0.0 }
    let s = kept.reduce(0, +)
    return kept.map { $0 / s }
}
show("top-k = 2 (только 2 лучших):", topK(softmax(logits), 2))

// 3. top-p (nucleus): оставить наименьшее множество с суммарной вероятностью >= p.
func topP(_ probs: [Double], _ p: Double) -> [Double] {
    let order = probs.indices.sorted { probs[$0] > probs[$1] }   // индексы по убыванию
    var cumulative = 0.0
    var keep = Set<Int>()
    for i in order {
        keep.insert(i)
        cumulative += probs[i]
        if cumulative >= p { break }   // как только накопили p — стоп
    }
    let kept = probs.indices.map { keep.contains($0) ? probs[$0] : 0.0 }
    let s = kept.reduce(0, +)
    return kept.map { $0 / s }
}
show("top-p = 0.9 (ядро на 90%):", topP(softmax(logits), 0.9))
