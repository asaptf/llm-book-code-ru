// Глава 22. Рассуждающие модели: голосование ответов и предел обучения на наградах.
//
// 1) Самосогласованность: задаём модели один вопрос N раз и берём самый частый ответ.
//    Помогает, если верный ответ встречается чаще любого неверного, и вредит, если
//    модель чаще всего ошибается одинаково.
// 2) pass@k: решена ли задача хотя бы одной из k попыток. Сравниваем модель до и после
//    обучения на наградах: первая попытка становится надёжнее, а редкие решения пропадают.
//
// Вероятности ответов игрушечные, подобраны для наглядности. Всё считается точно, по
// формулам, без случайных чисел и без настоящей модели.
//
// Запуск:
//     swift ch22_voting.swift

import Foundation

// Число сочетаний C(n, k) в Double.
func choose(_ n: Int, _ k: Int) -> Double {
    if k < 0 || k > n { return 0 }
    var r = 1.0
    for i in 0 ..< min(k, n - k) { r = r * Double(n - i) / Double(i + 1) }
    return r
}

// Вероятность, что голосование из n ответов выберет верный.
// right — доля верного ответа, wrong — доля самого популярного неверного,
// остальные ответы разные, и каждый встречается не больше раза.
func majorityAccuracy(right: Double, wrong: Double, n: Int) -> Double {
    let other = 1 - right - wrong
    var total = 0.0
    for c in 0 ... n {
        for w in 0 ... (n - c) {
            let o = n - c - w
            let p = choose(n, c) * choose(n - c, w)
                * pow(right, Double(c)) * pow(wrong, Double(w)) * pow(other, Double(o))
            let top = max(c, w, o > 0 ? 1 : 0)          // сколько голосов у победителя
            var tied = 0                                 // сколько ответов делят первое место
            if c == top { tied += 1 }
            if w == top { tied += 1 }
            if top == 1 { tied += o }
            if c == top { total += p / Double(tied) }   // ничья решается жребием
        }
    }
    return total
}

let questions: [(name: String, right: Double, wrong: Double)] = [
    ("17×24: верно 408, частая ошибка 418", 0.60, 0.20),
    ("трудная задача, ошибки разные", 0.35, 0.15),
    ("ручка и тетрадь: верно 5, ловушка 10", 0.30, 0.55),
]
let votes = [1, 5, 25, 64]

print("1) Голосование: вероятность, что победит верный ответ")
print("   " + "ответов:".padding(toLength: 38, withPad: " ", startingAt: 0) + votes.map { String(format: "%6d", $0) }.joined())
for q in questions {
    let row = votes.map { String(format: "%6.2f", majorityAccuracy(right: q.right, wrong: q.wrong, n: $0)) }
    print("   " + q.name.padding(toLength: 38, withPad: " ", startingAt: 0) + row.joined())
}

// pass@k: хотя бы одна из k независимых попыток верна.
func passAtK(_ p: Double, _ k: Int) -> Double { 1 - pow(1 - p, Double(k)) }

// Четыре задачи. До обучения модель изредка решает даже самые трудные. После обучения
// на наградах знакомые решения стали надёжными, а редкие почти исчезли.
let base:  [Double] = [0.60, 0.20, 0.05, 0.02]
let tuned: [Double] = [0.97, 0.80, 0.01, 0.00]
let ks = [1, 4, 16, 64, 256]

func average(_ ps: [Double], _ k: Int) -> Double {
    ps.map { passAtK($0, k) }.reduce(0, +) / Double(ps.count)
}

print("\n2) pass@k: доля задач, решённых хотя бы в одной из k попыток")
print("   попыток k:          " + ks.map { String(format: "%6d", $0) }.joined())
print("   до обучения:        " + ks.map { String(format: "%6.2f", average(base, $0)) }.joined())
print("   после обучения:     " + ks.map { String(format: "%6.2f", average(tuned, $0)) }.joined())
