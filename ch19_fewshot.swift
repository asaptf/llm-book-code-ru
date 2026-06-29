// Глава 19. Сборка few-shot промпта — на чистом Swift.
//
// «Обучение в контексте» (few-shot): мы НЕ дообучаем модель, а просто кладём
// в промпт несколько примеров «вход → ответ». Модель продолжает образец на новом
// входе. Покажем, как такой промпт собирается из частей.
//
// Запуск:
//     swift ch19_fewshot.swift

import Foundation

struct Example {
    let input: String
    let output: String
}

let task = "Определи тональность отзыва: позитив или негатив."
let shots = [
    Example(input: "Отличный фильм, всем советую!", output: "позитив"),
    Example(input: "Скучно, ушёл с середины.", output: "негатив"),
    Example(input: "Лучшая покупка за год.", output: "позитив"),
]
let query = "Деньги на ветер, не берите."

func buildFewShot(task: String, shots: [Example], query: String) -> String {
    var p = task + "\n\n"
    for s in shots {
        p += "Отзыв: \(s.input)\nТональность: \(s.output)\n\n"   // примеры-образцы
    }
    p += "Отзыв: \(query)\nТональность:"   // модель продолжит ИМЕННО здесь
    return p
}

print("Промпт, который реально уходит в модель:")
print(String(repeating: "-", count: 52))
print(buildFewShot(task: task, shots: shots, query: query))
print(" ⟵ здесь модель допишет «негатив», следуя образцу")
print(String(repeating: "-", count: 52))
print("Никакого дообучения: примеры в промпте задают шаблон, и предсказание")
print("следующего токена естественно продолжает его правильным ответом.")
