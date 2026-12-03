// Глава 26. Почему длинный контекст дорог и что дают гибридные модели.
//
// Обычное внимание хранит для каждого прочитанного токена ключ и значение в каждом
// слое (KV-кэш, Главы 18–20). Чем длиннее контекст, тем больше кэш. Линейные слои
// (семейство Mamba, линейное внимание) вместо этого держат состояние фиксированного
// размера: прочитал токен — обновил состояние, а сам токен не хранишь.
//
// Сравниваем три условные модели по 48 слоёв: внимание во всех слоях; гибрид, где
// внимание стоит в каждом четвёртом слое, а остальные линейные; и модель из одних
// линейных слоёв. Размеры условные, но того же порядка, что у открытых моделей
// 2025 года. Чистая арифметика, без MLX.
//
// Запуск:
//     swift ch26_hybrid.swift

import Foundation

let layers = 48
let kvBytesPerLayerPerToken = 8 * 128 * 2 * 2   // 8 KV-голов × 128 чисел × (K и V) × 2 байта
let stateBytesPerLayer = 16 * 128 * 128 * 2     // 16 голов × матрица 128×128 × 2 байта

func gib(_ bytes: Double) -> String { String(format: "%10.2f", bytes / 1_073_741_824) }

// Память под кэш и состояние для одной последовательности длиной n токенов.
func memory(tokens n: Int, attentionLayers: Int) -> Double {
    let linearLayers = layers - attentionLayers
    let cache = Double(n) * Double(attentionLayers) * Double(kvBytesPerLayerPerToken)
    let state = Double(linearLayers) * Double(stateBytesPerLayer)
    return cache + state
}

print("Условная модель: \(layers) слоёв; кэш внимания \(kvBytesPerLayerPerToken / 1024) КиБ на слой на токен;")
print("состояние линейного слоя \(stateBytesPerLayer / 1024) КиБ, сколько бы токенов модель ни прочитала.\n")
print("Память под кэш и состояние, ГиБ (одна последовательность):")
print("      токенов  внимание везде   гибрид 3:1  только линейные")
for n in [1_000, 32_000, 128_000, 1_000_000] {
    let label = String(format: "%13d", n)
    print(label + "      " + gib(memory(tokens: n, attentionLayers: layers))
          + "   " + gib(memory(tokens: n, attentionLayers: layers / 4))
          + "       " + gib(memory(tokens: n, attentionLayers: 0)))
}

// Сколько чисел из кэша читает слой внимания на одном шаге при длинном контексте:
// все ключи и значения до текущей позиции. Веса и запись состояния здесь не считаем.
// Линейный слой читает только своё состояние.
let n = 1_000_000
let attentionReads = n * kvBytesPerLayerPerToken / 2       // чисел по 2 байта
let linearReads = stateBytesPerLayer / 2
print("\nПри контексте в \(n) токенов на каждом шаге генерации один слой читает из памяти:")
print("  слой внимания:  \(attentionReads) чисел")
print("  линейный слой:  \(linearReads) чисел")
