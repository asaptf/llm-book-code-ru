# Глава 24. Маленький агент: модель-заглушка, два инструмента и цикл с предохранителями.
#
# Задача: сколько стоят ручка и тетрадь в магазине. Инструменты: price(товар) смотрит
# цену в каталоге, calc(a+b) складывает. Вместо настоящей LLM — заглушка с простыми
# правилами, поэтому пример запускается без ключей и без сети. Зато цикл настоящий:
# модель пишет вызов текстом, программа его разбирает, выполняет и кладёт результат
# обратно в историю.
#
# Три прогона: каталог исправен; каталог выдаёт неправдоподобную цену; каталог выдаёт
# неверную, но правдоподобную цену.
#
# Запуск:
#     python3 ch24_agent.py


# --- Модель-заглушка ---
# Смотрит на историю и решает: вызвать инструмент или ответить.
# Как и настоящая модель, она видит только текст в истории.
def model(history):
    def price(item):
        # Последний ответ инструмента о цене этого товара.
        for line in reversed(history):
            if line.startswith(f"РЕЗУЛЬТАТ price({item}) = "):
                value = line.split("=")[-1].strip()
                return int(value) if value.isdigit() else None   # как Int(...) в Swift
        return None

    pen = price("ручка")
    if pen is None:
        return "ВЫЗОВ price(ручка)"
    book = price("тетрадь")
    if book is None:
        return "ВЫЗОВ price(тетрадь)"
    # Здравый смысл модели: тетрадь дороже ста рублей — подозрительно, спросим ещё раз.
    if book > 100:
        return "ВЫЗОВ price(тетрадь)"
    if history and history[-1].startswith("РЕЗУЛЬТАТ calc("):
        return f"ОТВЕТ: ручка и тетрадь стоят {history[-1].split('=')[-1].strip()} ₽"
    return f"ВЫЗОВ calc({pen}+{book})"


# --- Инструменты ---
def calc(expr):
    return str(sum(int(p) for p in expr.split("+")))


# --- Цикл агента ---
def run_agent(title, catalog):
    print(f"\n{title}")
    history = ["ЗАДАЧА: сколько стоят ручка и тетрадь?"]
    last_call = ""
    for step in range(1, 7):                              # предохранитель 1: не больше 6 шагов
        reply = model(history)
        print(f"  шаг {step}. {reply}")
        history.append(reply)
        if reply.startswith("ОТВЕТ"):
            return
        if not reply.startswith("ВЫЗОВ "):
            print("  СТОП: непонятный ответ модели")
            return
        call = reply[len("ВЫЗОВ "):]
        if call == last_call:                             # предохранитель 2: повтор того же вызова
            print(f"  СТОП: модель повторяет {call}. Зовём человека.")
            return
        last_call = call
        name = call.split("(")[0]
        arg = call[len(name) + 1:-1]
        if name == "price":
            result = str(catalog[arg]) if arg in catalog else "нет такого товара"
        elif name == "calc":
            result = calc(arg)
        else:
            result = "нет такого инструмента"
        line = f"РЕЗУЛЬТАТ {call} = {result}"
        print(f"         {line}")
        history.append(line)
    print("  СТОП: шаги кончились")


run_agent("1) Каталог исправен", {"ручка": 105, "тетрадь": 5})
run_agent("2) Цена в копейках вместо рублей", {"ручка": 105, "тетрадь": 500})
run_agent("3) Устаревшая цена", {"ручка": 105, "тетрадь": 50})
