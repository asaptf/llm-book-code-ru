// Глава 20. Водяной знак в выборе токенов: как его поставить и как заметить.
//
// Схема Kirchenbauer et al. (2023). По секретному ключу и предыдущему токену словарь
// делится на «зелёную» и «красную» половины. Перед softmax к логитам зелёных токенов
// прибавляют δ, и они выпадают чаще. Детектор с тем же ключом считает зелёные токены:
// в тексте без метки их около половины, в тексте с меткой заметно больше.
//
// Вместо обученной модели — условная: логиты для каждой пары (предыдущий токен,
// следующий) берутся из детерминированного генератора. Читать её «текст» не нужно,
// важны только номера токенов. В статье словарь делят ровно пополам; здесь для простоты
// по ключу подбрасывают монетку за каждый токен, и зелёных выходит около половины. Всё воспроизводимо, без MLX и без сети.
//
// Запуск:
//     swift ch20_watermark.swift

import Foundation

// Перемешивание битов (финализатор SplitMix64): одно число на входе — «случайное» на выходе.
func mix(_ x: UInt64) -> UInt64 {
    var z = x &+ 0x9E3779B97F4A7C15
    z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
    return z ^ (z >> 31)
}
func unit(_ x: UInt64) -> Double { Double(mix(x) >> 11) / 9_007_199_254_740_992.0 }   // [0, 1)
func pair(_ a: Int, _ b: Int, _ salt: UInt64) -> UInt64 {
    (UInt64(a) &* 1_000_003) ^ (UInt64(b) &* 0x9E3779B1) ^ salt
}

let vocab = 1000          // размер словаря
let delta = 2.0           // насколько поднимаем логиты зелёных токенов
let key: UInt64 = 2023    // секретный ключ метки

// Зелёный ли токен после prev? Решает ключ: для каждой пары — своя «монетка».
func isGreen(prev: Int, token: Int) -> Bool {
    (mix(pair(prev, token, key)) & 1) == 1
}

// Условная модель. В «уверенном» режиме у каждого контекста есть фаворит с огромным
// логитом — как после «Кошка села на…», где почти всегда идёт «коврик».
func logits(prev: Int, confident: Bool) -> [Double] {
    let favorite = Int(mix(UInt64(prev) &+ 777) % UInt64(vocab))
    return (0 ..< vocab).map { i in
        var z = 4.0 * unit(pair(prev, i, 0xABCDEF))
        if confident && i == favorite { z += 12.0 }
        return z
    }
}

struct Rng {
    var state: UInt64
    mutating func next() -> Double { state &+= 1; return unit(state) }
}

func generate(length: Int, watermark: Bool, confident: Bool, seed: UInt64) -> [Int] {
    var rng = Rng(state: seed)
    var tokens = [0]                                   // токен начала текста
    for _ in 0 ..< length {
        let prev = tokens.last!
        var z = logits(prev: prev, confident: confident)
        if watermark {
            for i in 0 ..< vocab where isGreen(prev: prev, token: i) { z[i] += delta }
        }
        let m = z.max()!
        let e = z.map { exp($0 - m) }
        let s = e.reduce(0, +)
        let r = rng.next() * s                         // точка на полоске длины s
        var cumulative = 0.0
        var pick = vocab - 1
        for i in 0 ..< vocab {
            cumulative += e[i]
            if r < cumulative { pick = i; break }
        }
        tokens.append(pick)
    }
    return tokens
}

// «Пересказ»: каждый токен с вероятностью share заменяем случайным.
func paraphrase(_ tokens: [Int], share: Double, seed: UInt64) -> [Int] {
    var rng = Rng(state: seed)
    return tokens.enumerated().map { (t, tok) in
        if t > 0 && rng.next() < share { return Int(rng.next() * Double(vocab)) }
        return tok
    }
}

// Детектор: сколько токенов зелёные и насколько это больше ожидаемой половины.
func detect(_ tokens: [Int]) -> (scored: Int, green: Int, z: Double) {
    var green = 0
    for t in 1 ..< tokens.count where isGreen(prev: tokens[t - 1], token: tokens[t]) { green += 1 }
    let n = Double(tokens.count - 1)
    let z = (Double(green) - 0.5 * n) / (0.5 * n.squareRoot())
    return (tokens.count - 1, green, z)
}

let samples: [(tokens: [Int], answer: String)] = [
    (generate(length: 200, watermark: true, confident: false, seed: 1), "с меткой"),
    (generate(length: 25, watermark: false, confident: false, seed: 2), "без метки"),
    (generate(length: 25, watermark: true, confident: false, seed: 3), "с меткой, но короткий"),
    (paraphrase(generate(length: 200, watermark: true, confident: false, seed: 4), share: 0.3, seed: 40),
     "с меткой, 30% токенов заменено"),
    (generate(length: 200, watermark: false, confident: false, seed: 5), "без метки"),
    (generate(length: 200, watermark: true, confident: true, seed: 6), "с меткой, но модель почти всегда уверена"),
]

print("Шесть образцов. В каких стоит метка? Порог детектора: z > 4.\n")
print("  образец  токенов  зелёных  ожидалось без метки      z   вердикт")
for (k, s) in samples.enumerated() {
    let d = detect(s.tokens)
    let verdict = d.z > 4 ? "метка" : "не видно"
    print(String(format: "  %5d  %8d  %7d  %15.1f  %13.1f   ", k + 1, d.scored, d.green, 0.5 * Double(d.scored), d.z) + verdict)
}
print("\nОтветы:")
for (k, s) in samples.enumerated() { print("  \(k + 1) — \(s.answer)") }
