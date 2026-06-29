// Глава 16. Сколько параметров в нашей мини-GPT — на чистом Swift (без MLX).
//
// Считаем число обучаемых весов по гиперпараметрам, повторяя структуру GPT.swift
// из репозитория. Помогает прочувствовать, из чего складывается размер модели
// (и проверить формулу ~12·d²·N из главы 11).
//
// Запуск:
//     swift ch16_paramcount.swift

import Foundation

// Гиперпараметры по умолчанию из Config.swift.
let nEmbd = 128
let nHead = 4
let nLayer = 4
let blockSize = 64
let vocabSize = 65          // примерно столько уникальных символов в образце Шекспира
let mlpHidden = 4 * nEmbd   // классическое ×4 расширение FFN

// Линейный слой: inDim*outDim весов + (опционально) outDim смещений.
func linear(_ inDim: Int, _ outDim: Int, bias: Bool) -> Int {
    inDim * outDim + (bias ? outDim : 0)
}
let layerNorm = 2 * nEmbd   // обучаемые масштаб (γ) и сдвиг (β)

// Один блок трансформера (как в GPT.swift):
let attn = 4 * linear(nEmbd, nEmbd, bias: false)   // Q, K, V и выходная проекция — без bias
let mlp = linear(nEmbd, mlpHidden, bias: true) + linear(mlpHidden, nEmbd, bias: true)
let block = layerNorm /*ln1*/ + attn + layerNorm /*ln2*/ + mlp

// Вся модель:
let tokenEmb = vocabSize * nEmbd     // таблица эмбеддингов токенов
let posEmb = blockSize * nEmbd       // таблица эмбеддингов позиций
let head = linear(nEmbd, vocabSize, bias: false)   // проекция в логиты
let total = tokenEmb + posEmb + nLayer * block + layerNorm /*lnFinal*/ + head

print("Параметры мини-GPT (nEmbd=\(nEmbd), nLayer=\(nLayer), nHead=\(nHead), vocab=\(vocabSize)):")
print("  эмбеддинги токенов : \(tokenEmb)")
print("  эмбеддинги позиций : \(posEmb)")
print("  один блок          : \(block)  × \(nLayer) слоя = \(nLayer * block)")
print("  финальный LayerNorm: \(layerNorm)")
print("  голова (logits)    : \(head)")
print("  ─────────────")
print("  ВСЕГО: \(total)  (≈ \(String(format: "%.2f", Double(total) / 1e6)) млн параметров)")
print("\nСравните: GPT-2 (small) — 124 млн, GPT-3 — 175 млрд. Наша — игрушечная, и это хорошо для учёбы.")
