// Глава 6. Forward pass крошечной нейросети — на чистом Swift.
//
// Двухслойная сеть: 3 входа -> скрытый слой из 4 нейронов (ReLU) -> 1 выход.
// Никаких ML-библиотек: видно каждое умножение.
//
// Запуск:
//     swift ch06_forward.swift

import Foundation

/// Активация ReLU: отрицательное обнуляем, положительное пропускаем.
func relu(_ x: Double) -> Double { max(0.0, x) }

/// Тождественная активация — «оставить как есть» (для выходного слоя).
func identity(_ x: Double) -> Double { x }

/// Один нейрон: взвешенная сумма входов + смещение (без активации).
func neuron(_ x: [Double], _ w: [Double], _ b: Double) -> Double {
    zip(x, w).reduce(0.0) { $0 + $1.0 * $1.1 } + b
}

/// Слой: применяем каждый нейрон (строку W) к входу x, затем активацию.
func layer(_ x: [Double], _ W: [[Double]], _ b: [Double],
           _ activation: (Double) -> Double) -> [Double] {
    zip(W, b).map { activation(neuron(x, $0.0, $0.1)) }
}

// --- Веса сети (в реальности они выучиваются; здесь заданы вручную) ---
let W1: [[Double]] = [
    [0.5, -0.2, 0.1],
    [0.3, 0.8, -0.5],
    [-0.4, 0.2, 0.9],
    [0.1, 0.1, 0.1],
]
let b1 = [0.0, 0.1, -0.2, 0.05]

let W2: [[Double]] = [[0.7, -0.6, 0.2, 1.0]]   // один выходной нейрон, 4 веса
let b2 = [0.0]

/// Прямой проход: вход -> скрытый слой (ReLU) -> выход (без активации).
func forward(_ x: [Double]) -> (h: [Double], y: [Double]) {
    let h = layer(x, W1, b1, relu)
    let y = layer(h, W2, b2, identity)
    return (h, y)
}

let x = [1.0, 2.0, -1.0]
let (h, y) = forward(x)
func r(_ v: [Double]) -> [Double] { v.map { ($0 * 1000).rounded() / 1000 } }
print("Вход:        \(x)")
print("Скрытый слой: \(r(h))")
print("Выход сети:   \(r(y))")
