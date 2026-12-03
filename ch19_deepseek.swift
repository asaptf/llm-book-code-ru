// Глава 19. Открываем настоящую модель: параметры DeepSeek-V3 по её конфигурации.
//
// Та же арифметика, что в ch16_paramcount.swift, но для модели на 671 млрд параметров.
// Числа взяты из опубликованного config.json и технического отчёта DeepSeek-V3.
// Скачивать веса не нужно: считаем по размерам матриц.
//
// 1) Сколько параметров всего и сколько работает на одном токене (смесь экспертов).
// 2) Сколько памяти занимают веса при разной разрядности.
// 3) Сколько весит KV-кэш при обычном внимании и при сжатом (MLA).
//
// Запуск:
//     swift ch19_deepseek.swift

import Foundation

// --- Конфигурация DeepSeek-V3 (config.json) ---
let vocab = 129_280          // словарь
let d = 7168                 // ширина вектора (hidden_size)
let layers = 61              // слоёв трансформера
let denseLayers = 3          // первые три слоя с обычным FFN, остальные со смесью экспертов
let denseHidden = 18_432     // ширина обычного FFN
let expertHidden = 2048      // ширина FFN одного эксперта
let routedExperts = 256      // экспертов, из которых выбирает маршрутизатор
let sharedExperts = 1        // общий эксперт работает на каждом токене
let activeExperts = 8        // сколько выбранных экспертов работает на токене
let heads = 128              // голов внимания
let qRank = 1536             // сжатие запроса (MLA)
let kvRank = 512             // сжатие ключей и значений (MLA)
let headDim = 128            // размер головы для ключа/запроса и для значения
let ropeDim = 64             // часть головы с позиционным кодированием RoPE

// Наша мини-GPT из главы 16 — для сравнения.
let miniGPT = 814_848

func linear(_ inDim: Int, _ outDim: Int) -> Int { inDim * outDim }   // без смещений
func ffn(_ hidden: Int) -> Int { 3 * linear(d, hidden) }   // SwiGLU: три матрицы вместо двух

// Внимание MLA: запрос и пара «ключ-значение» проходят через узкие проекции.
let attention =
    linear(d, qRank) + qRank +                                 // сжать запрос (+ нормировка)
    linear(qRank, heads * (headDim + ropeDim)) +               // развернуть запрос по головам
    linear(d, kvRank + ropeDim) + kvRank +                     // сжать ключ и значение (+ нормировка)
    linear(kvRank, heads * (headDim + headDim)) +              // развернуть ключи и значения
    linear(heads * headDim, d)                                 // выходная проекция
let norms = 2 * d                                              // две нормировки на слой

let expert = ffn(expertHidden)
let router = linear(d, routedExperts) + routedExperts   // оценки экспертов + поправки балансировки
let moeAll = (routedExperts + sharedExperts) * expert + router
let moeActive = (activeExperts + sharedExperts) * expert + router
let moeLayers = layers - denseLayers

let embeddings = 2 * vocab * d     // таблица токенов на входе и голова логитов на выходе
let common = embeddings + layers * (attention + norms) + denseLayers * ffn(denseHidden) + d
let total = common + moeLayers * moeAll
let active = common + moeLayers * moeActive
let perToken = active - vocab * d + d   // из входной таблицы токен берёт одну строку

func billions(_ n: Int) -> String { String(format: "%.1f", Double(n) / 1e9) }

print("1) Параметры DeepSeek-V3:")
print("  внимание (MLA), один слой: \(attention)")
print("  один эксперт:              \(expert)")
print("  слой со смесью экспертов:  \(moeAll) (все \(routedExperts + sharedExperts) экспертов)")
print("  всего:                     \(billions(total)) млрд")
print("  работает на одном токене:  \(billions(active)) млрд",
      "(\(String(format: "%.1f", 100 * Double(active) / Double(total)))%)")
print("  это больше нашей мини-GPT из главы 16 в \(total / miniGPT) раз")

print("\n2) Память под веса (все \(billions(total)) млрд должны лежать в памяти):")
for (name, bytes) in [("bf16", 2.0), ("fp8 ", 1.0), ("int4", 0.5)] {
    let all = Double(total) * bytes / 1e9
    let read = Double(perToken) * bytes / 1e9
    print("  \(name): \(String(format: "%5.0f", all)) ГБ весов, на шаг одного запроса нужно",
          "≈ \(String(format: "%4.1f", read)) ГБ")
}

// KV-кэш: что модель хранит о каждом прочитанном токене, чтобы не пересчитывать.
let mhaPerToken = layers * 2 * heads * headDim        // обычное внимание: K и V всех голов
let mlaPerToken = layers * (kvRank + ropeDim)         // MLA: сжатый вектор и кусок RoPE
let context = 128 * 1024                              // 128 тыс. токенов контекста
func gib(_ numbers: Int) -> String { String(format: "%.1f", Double(numbers * 2) / 1_073_741_824) }

print("\n3) KV-кэш на один токен, чисел (в bf16 по 2 байта):")
print("  обычное внимание (K и V по 128 на голову): \(mhaPerToken)")
print("  MLA:                                       \(mlaPerToken)",
      "(в \(String(format: "%.0f", Double(mhaPerToken) / Double(mlaPerToken))) раз меньше)")
print("  на \(context) токенов: \(gib(mhaPerToken * context)) ГиБ против \(gib(mlaPerToken * context)) ГиБ")
