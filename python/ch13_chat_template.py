# Глава 13. Шаблон диалога (chat template) — на чистом Python.
#
# После дообучения модель ждёт ввод в особом формате: реплики обёрнуты в служебные
# токены (из гл. 3), по которым модель понимает, где чья очередь и где заканчивается
# ответ. Покажем популярный формат ChatML.
#
# Запуск:
#     python3 ch13_chat_template.py

chat = [
    {"role": "system", "content": "Ты вежливый помощник."},   # role: system | user | assistant
    {"role": "user", "content": "Столица Франции?"},
    {"role": "assistant", "content": "Париж."},
    {"role": "user", "content": "А Италии?"},
]


def apply_chat_template(messages):
    """Склеиваем реплики в единую строку со служебными токенами."""
    s = ""
    for m in messages:
        s += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
    s += "<|im_start|>assistant\n"   # приглашение: «теперь твоя очередь, ассистент»
    return s


print("Что на самом деле получает модель (а не просто «А Италии?»):")
print("-" * 50)
print(apply_chat_template(chat), end="")
print("-" * 50)
print("Дальше модель продолжит текст после последнего <|im_start|>assistant —")
print("и это продолжение мы показываем пользователю как «ответ».")
