// Глава 9. Feed-forward сеть (FFN) трансформера — на чистом Swift.
//
// FFN обрабатывает КАЖДЫЙ токен по отдельности: расширяет его вектор (обычно ×4),
// пропускает через нелинейность GELU и сжимает обратно. Именно здесь, как считают,
// хранится львиная доля «знаний» модели.
//
// Запуск:
//     swift ch09_ffn.swift
//
// Боевая версия — в companion-репозитории: mini-gpt/Sources/MiniGPT/GPT.swift

import Foundation

// GELU — гладкая активация (приближение через tanh), как в GPT.
// Похожа на ReLU, но без излома: отрицательные значения гасятся плавно.
func gelu(_ x: Double) -> Double {
    0.5 * x * (1.0 + tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
}

// Линейный слой: y_i = (строка W_i · x) + b_i. Размер выхода = число строк W.
func linear(_ x: [Double], _ W: [[Double]], _ b: [Double]) -> [Double] {
    zip(W, b).map { row, bias in zip(x, row).reduce(bias) { $0 + $1.0 * $1.1 } }
}

let dModel = 4      // размерность вектора токена
let dFF = 16        // «расширенная» внутренняя размерность (×4)

// Веса заполняем детерминированной формулой (вместо случайных) — для воспроизводимости.
func w(_ i: Int, _ j: Int) -> Double { sin(Double(i * 7 + j * 3)) * 0.3 }
let W1 = (0..<dFF).map    { i in (0..<dModel).map { j in w(i, j) } }   // dFF × dModel
let b1 = [Double](repeating: 0.0, count: dFF)
let W2 = (0..<dModel).map { i in (0..<dFF).map    { j in w(i, j) } }   // dModel × dFF
let b2 = [Double](repeating: 0.0, count: dModel)

// FFN(x) = W2 · GELU(W1·x + b1) + b2
func ffn(_ x: [Double]) -> [Double] {
    let hidden = linear(x, W1, b1).map(gelu)   // расширили до dFF и применили GELU
    return linear(hidden, W2, b2)              // сжали обратно до dModel
}

// Покажем форму активации GELU.
print("GELU гасит отрицательные плавно:")
for x in [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0] {
    print("  gelu(\(String(format: "%+.1f", x))) = \(String(format: "%+.3f", gelu(x)))")
}

let x = [1.0, 0.5, -0.5, 2.0]
print("\nВход FFN:  \(x)")
print("Выход FFN: \(ffn(x).map { ($0 * 1000).rounded() / 1000 })")
