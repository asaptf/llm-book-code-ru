// Глава 23. Поиск BM25 — первая половина RAG, на чистом Swift (без MLX/LLM).
//
// Упрощённая версия BM25.swift из swift-rag: строим обратный индекс по кускам
// текста и ранжируем их для запроса классической формулой BM25. «База знаний» —
// пять строк из справочника магазина. Три запроса: один находит нужный кусок, два
// других не находят ничего, хотя ответ в базе есть. BM25 сравнивает слова буквально,
// а «тетрадка» и «тетрадь» для него разные слова. Полностью детерминированно.
//
// Запуск:
//     swift ch23_bm25.swift

import Foundation

// «Корпус» из коротких кусков (chunks) на разные темы.
let chunks = [
    "Тетрадь в клетку, 48 листов: 5 ₽.",
    "Тетрадь для нот, 24 листа: 60 ₽.",
    "Ручка шариковая синяя: 105 ₽.",
    "Магазин открыт с девяти до двадцати, в воскресенье выходной.",
    "Возврат товара в течение 14 дней при наличии чека.",
]

let stopwords: Set<String> = ["и", "в", "на", "с", "из", "для", "по", "к", "у",
                              "о", "а", "но", "что", "как", "это", "ли", "до", "при"]

// Анализатор: нижний регистр, разбить на слова, выкинуть короткие и стопслова.
func analyze(_ text: String) -> [String] {
    var terms: [String] = [], cur = ""
    func emit() {
        defer { cur = "" }
        if cur.count >= 2 && !stopwords.contains(cur) { terms.append(cur) }
    }
    for ch in text.lowercased() {
        if ch.isLetter || ch.isNumber { cur.append(ch) } else { emit() }
    }
    emit()
    return terms
}

// Строим обратный индекс: term -> [(номер куска, сколько раз встретился)].
var postings: [String: [(doc: Int, tf: Int)]] = [:]
var docLen = [Int]()
for (i, c) in chunks.enumerated() {
    let terms = analyze(c)
    docLen.append(terms.count)
    var tf = [String: Int]()
    for t in terms { tf[t, default: 0] += 1 }
    for (t, n) in tf { postings[t, default: []].append((i, n)) }
}
let avgLen = Double(docLen.reduce(0, +)) / Double(chunks.count)

// Поиск BM25.
func search(_ query: String, k1: Double = 1.5, b: Double = 0.75) -> [(doc: Int, score: Double)] {
    let N = Double(chunks.count)
    var scores = [Double](repeating: 0, count: chunks.count)
    for term in Set(analyze(query)) {
        guard let list = postings[term] else { continue }
        let df = Double(list.count)
        let idf = log(1.0 + (N - df + 0.5) / (df + 0.5))            // редкое слово важнее
        for p in list {
            let tf = Double(p.tf), dl = Double(docLen[p.doc])
            let denom = tf + k1 * (1 - b + b * dl / avgLen)         // нормировка длины
            scores[p.doc] += idf * (tf * (k1 + 1)) / denom
        }
    }
    return scores.enumerated().filter { $0.element > 0 }
        .map { (doc: $0.offset, score: $0.element) }
        .sorted { $0.score > $1.score }
}

for query in ["сколько стоит тетрадь в клетку", "почём тетрадка", "можно ли вернуть ручку"] {
    print("Запрос: \"\(query)\"")
    print("  слова запроса: \(Set(analyze(query)).sorted().joined(separator: ", "))")
    let hits = search(query)
    if hits.isEmpty { print("  ничего не найдено") }
    for hit in hits {
        print("  [\(String(format: "%.3f", hit.score))]  \(chunks[hit.doc])")
    }
    print()
}
