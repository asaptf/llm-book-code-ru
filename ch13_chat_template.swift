// Глава 13. Шаблон диалога (chat template) — на чистом Swift.
//
// После дообучения модель ждёт ввод в особом формате: реплики обёрнуты в служебные
// токены (из гл. 3), по которым модель понимает, где чья очередь и где заканчивается
// ответ. Покажем популярный формат ChatML.
//
// Запуск:
//     swift ch13_chat_template.swift

import Foundation

struct Message {
    let role: String       // "system" | "user" | "assistant"
    let content: String
}

let chat = [
    Message(role: "system", content: "Ты вежливый помощник."),
    Message(role: "user", content: "Столица Франции?"),
    Message(role: "assistant", content: "Париж."),
    Message(role: "user", content: "А Италии?"),
]

// Склеиваем реплики в единую строку со служебными токенами.
func applyChatTemplate(_ messages: [Message]) -> String {
    var s = ""
    for m in messages {
        s += "<|im_start|>\(m.role)\n\(m.content)<|im_end|>\n"
    }
    s += "<|im_start|>assistant\n"   // приглашение: «теперь твоя очередь, ассистент»
    return s
}

print("Что на самом деле получает модель (а не просто «А Италии?»):")
print(String(repeating: "-", count: 50))
print(applyChatTemplate(chat), terminator: "")
print(String(repeating: "-", count: 50))
print("Дальше модель продолжит текст после последнего <|im_start|>assistant —")
print("и это продолжение мы показываем пользователю как «ответ».")
