// Глава 24. Маленький агент: модель-заглушка, два инструмента и цикл с предохранителями.
//
// Задача: сколько стоят ручка и тетрадь в магазине. Инструменты: price(товар) смотрит
// цену в каталоге, calc(a+b) складывает. Вместо настоящей LLM — заглушка с простыми
// правилами, поэтому пример запускается без ключей и без сети. Зато цикл настоящий:
// модель пишет вызов текстом, программа его разбирает, выполняет и кладёт результат
// обратно в историю.
//
// Три прогона: каталог исправен; каталог выдаёт неправдоподобную цену; каталог выдаёт
// неверную, но правдоподобную цену.
//
// Запуск:
//     swift ch24_agent.swift

import Foundation

// --- Модель-заглушка ---
// Смотрит на историю и решает: вызвать инструмент или ответить.
// Как и настоящая модель, она видит только текст в истории.
func model(_ history: [String]) -> String {
    func price(_ item: String) -> Int? {
        // Последний ответ инструмента о цене этого товара.
        for line in history.reversed() where line.hasPrefix("РЕЗУЛЬТАТ price(\(item)) = ") {
            return Int(line.split(separator: "=").last!.trimmingCharacters(in: .whitespaces))
        }
        return nil
    }
    guard let pen = price("ручка") else { return "ВЫЗОВ price(ручка)" }
    guard let book = price("тетрадь") else { return "ВЫЗОВ price(тетрадь)" }
    // Здравый смысл модели: тетрадь дороже ста рублей — подозрительно, спросим ещё раз.
    if book > 100 { return "ВЫЗОВ price(тетрадь)" }
    if let sum = history.last, sum.hasPrefix("РЕЗУЛЬТАТ calc(") {
        return "ОТВЕТ: ручка и тетрадь стоят \(sum.split(separator: "=").last!.trimmingCharacters(in: .whitespaces)) ₽"
    }
    return "ВЫЗОВ calc(\(pen)+\(book))"
}

// --- Инструменты ---
func calc(_ expr: String) -> String {
    let parts = expr.split(separator: "+").compactMap { Int($0) }
    return String(parts.reduce(0, +))
}

// --- Цикл агента ---
func runAgent(title: String, catalog: [String: Int]) {
    print("\n\(title)")
    var history = ["ЗАДАЧА: сколько стоят ручка и тетрадь?"]
    var lastCall = ""
    for step in 1 ... 6 {                                   // предохранитель 1: не больше 6 шагов
        let reply = model(history)
        print("  шаг \(step). \(reply)")
        history.append(reply)
        if reply.hasPrefix("ОТВЕТ") { return }
        guard reply.hasPrefix("ВЫЗОВ ") else { print("  СТОП: непонятный ответ модели"); return }
        let call = String(reply.dropFirst("ВЫЗОВ ".count))
        if call == lastCall {                               // предохранитель 2: повтор того же вызова
            print("  СТОП: модель повторяет \(call). Зовём человека.")
            return
        }
        lastCall = call
        let name = String(call.prefix { $0 != "(" })
        let arg = String(call.dropFirst(name.count + 1).dropLast())
        let result: String
        switch name {
        case "price": result = catalog[arg].map(String.init) ?? "нет такого товара"
        case "calc":  result = calc(arg)
        default:      result = "нет такого инструмента"
        }
        let line = "РЕЗУЛЬТАТ \(call) = \(result)"
        print("         \(line)")
        history.append(line)
    }
    print("  СТОП: шаги кончились")
}

runAgent(title: "1) Каталог исправен", catalog: ["ручка": 105, "тетрадь": 5])
runAgent(title: "2) Цена в копейках вместо рублей", catalog: ["ручка": 105, "тетрадь": 500])
runAgent(title: "3) Устаревшая цена", catalog: ["ручка": 105, "тетрадь": 50])
