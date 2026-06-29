// Глава 7. Градиентный спуск вживую — на чистом Swift.
//
// Обучаем простейшую модель y = w*x + b подгонять точки, порождённые правилом
// y = 2x + 1. Модель этого правила не знает — она находит w и b сама, шагая
// вниз по склону ошибки. Виден весь цикл: forward -> loss -> backward -> update.
//
// Запуск:
//     swift ch07_gradient_descent.swift

import Foundation

// Данные сгенерированы по правилу y = 2x + 1 (модель его НЕ знает).
let data: [(Double, Double)] = [(1, 3), (2, 5), (3, 7), (4, 9)]

var w = 0.0   // стартовые «случайные» (здесь нулевые) параметры
var b = 0.0
let lr = 0.01 // скорость обучения — размер шага вниз по склону
let n = Double(data.count)

func f(_ x: Double, _ d: Int) -> String { String(format: "%.\(d)f", x) }

for epoch in 1...1000 {
    var gradW = 0.0, gradB = 0.0, loss = 0.0
    for (x, y) in data {
        let pred = w * x + b      // FORWARD: предсказание
        let err = pred - y        // ошибка на примере
        loss += err * err         // LOSS: квадрат ошибки (MSE)
        gradW += 2 * err * x      // BACKWARD: d(err^2)/dw
        gradB += 2 * err          //           d(err^2)/db
    }
    // UPDATE: шаг против усреднённого градиента
    w -= lr * gradW / n
    b -= lr * gradB / n
    if epoch % 200 == 0 {
        print("эпоха \(epoch): потеря=\(f(loss / n, 4))  w=\(f(w, 3))  b=\(f(b, 3))")
    }
}

print("\nИтог: модель выучила y = \(f(w, 3))*x + \(f(b, 3))  (истина: 2*x + 1)")
