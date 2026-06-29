// Глава 8. Самовнимание (self-attention) с причинной маской — на чистом Swift.
//
// Показываем сердце трансформера на трёх игрушечных токенах: как каждое слово
// собирает контекст, сравнивая свой запрос (Q) с ключами (K) остальных слов и
// складывая их значения (V) с весами внимания. Причинная маска запрещает
// «подглядывать в будущее» — ровно как при генерации в GPT.
//
// Запуск:
//     swift ch08_attention.swift
//
// Полная реализация многоголового внимания — в companion-репозитории:
//   mini-gpt/Sources/MiniGPT/GPT.swift

import Foundation

// 3 токена, эмбеддинги размерности d = 4 (игрушечные).
let X: [[Double]] = [
    [1, 0, 1, 0],
    [0, 1, 0, 1],
    [1, 1, 0, 0],
]
let n = X.count
let d = X[0].count
let scale = 1.0 / Double(d).squareRoot()   // делитель 1/√d для устойчивости

// Проекции Q, K, V. Чтобы сосредоточиться на самой идее внимания, берём
// единичные матрицы → Q = K = V = X. В реальной модели это обучаемые
// матрицы Wq, Wk, Wv (см. инженерную вставку в главе).
let Q = X, K = X, V = X

func dot(_ a: [Double], _ b: [Double]) -> Double {
    zip(a, b).reduce(0.0) { $0 + $1.0 * $1.1 }
}

func softmax(_ xs: [Double]) -> [Double] {
    let m = xs.max()!
    let e = xs.map { exp($0 - m) }
    let s = e.reduce(0.0, +)
    return e.map { $0 / s }
}

// Для каждого токена i считаем внимание по токенам j (причинная маска: j <= i).
for i in 0..<n {
    // 1. score(i, j) = (Q_i · K_j) / √d — но только для j <= i (не смотрим вперёд).
    var scores: [Double] = []
    for j in 0...i { scores.append(dot(Q[i], K[j]) * scale) }

    // 2. softmax по доступным позициям → веса внимания (в сумме = 1).
    let weights = softmax(scores)

    // 3. выход = взвешенная сумма значений V_j.
    var out = [Double](repeating: 0.0, count: d)
    for j in 0...i {
        for k in 0..<d { out[k] += weights[j] * V[j][k] }
    }

    let w = weights.map { String(format: "%.2f", $0) }.joined(separator: ", ")
    let o = out.map { String(format: "%.2f", $0) }.joined(separator: ", ")
    print("токен \(i + 1): веса=[\(w)]  →  выход=[\(o)]")
}
