// Глава 5. Softmax, кросс-энтропия и перплексия — на чистом Swift.
//
// Показываем весь «выходной» механизм языковой модели на одном шаге предсказания:
// логиты -> softmax -> вероятности -> потеря -> перплексия.
//
// Запуск:
//     swift ch05_softmax_loss.swift

import Foundation

// Логиты — «сырые баллы», которые выдала бы сеть для четырёх кандидатов.
// Массив пар (а не словарь), чтобы сохранить порядок при выводе.
let logits: [(String, Double)] = [
    ("коврик", 2.1), ("диван", 0.8), ("стол", -0.5), ("окно", 0.1),
]

/// Превращает логиты в вероятности. Вычитаем максимум для устойчивости.
func softmax(_ scores: [(String, Double)]) -> [(String, Double)] {
    let m = scores.map { $0.1 }.max()!
    let exps = scores.map { ($0.0, exp($0.1 - m)) }   // шаг 1: экспонента
    let Z = exps.reduce(0.0) { $0 + $1.1 }            // нормировочная сумма
    return exps.map { ($0.0, $0.1 / Z) }              // шаг 2: деление на сумму
}

func f(_ x: Double, _ d: Int = 3) -> String { String(format: "%.\(d)f", x) }

let probs = softmax(logits)

print("Вероятности после softmax (в сумме = 1):")
for (w, p) in probs.sorted(by: { $0.1 > $1.1 }) {
    let bar = String(repeating: "█", count: Int((p * 30).rounded()))
    print("  \(w)\t\(f(p))  \(bar)")
}
let total = probs.reduce(0.0) { $0 + $1.1 }
print("  (проверка суммы: \(f(total)))")

// В обучающем тексте на самом деле стояло слово "коврик" — это правильный ответ.
let trueToken = "коврик"
let pTrue = probs.first { $0.0 == trueToken }!.1
let loss = -log(pTrue)          // кросс-энтропия одного шага
let ppl = exp(loss)             // перплексия одного шага

print("\nПравильный токен: \(trueToken)")
print("Потеря  -log(p): \(f(loss))")
print("Перплексия e^loss: \(f(ppl, 2))  (≈ между столькими вариантами модель мечется)")

let pStol = probs.first { $0.0 == "стол" }!.1
print("\nЕсли бы верным был 'стол': потеря \(f(-log(pStol))) — штраф намного больше.")
