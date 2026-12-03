# Глава 20. Поиск BM25 — ядро RAG, на чистом Python (без LLM).
#
# Упрощённая версия BM25.swift из swift-rag: строим обратный индекс по кускам
# текста и ранжируем их для запроса классической формулой BM25. Это «retrieval»
# (поиск) — первая половина RAG. Полностью детерминированно.
#
# Запуск:
#     python3 ch20_bm25.py

import math

# «Корпус» из коротких кусков (chunks) на разные темы.
chunks = [
    "Велосипед — двухколёсный транспорт, приводимый в движение педалями.",
    "Пчёлы собирают нектар с цветов и производят мёд в своих ульях.",
    "Вулкан извергает раскалённую лаву и пепел из земной коры.",
    "Горный велосипед имеет широкие шины и амортизаторы для бездорожья.",
]

stopwords = {"и", "в", "на", "с", "из", "для", "по", "к", "у",
             "о", "а", "но", "что", "как", "это", "свой", "своих"}


def analyze(text):
    """Анализатор: нижний регистр, разбить на слова, выкинуть короткие и стопслова."""
    terms, cur = [], ""

    def emit():
        if len(cur) >= 2 and cur not in stopwords:
            terms.append(cur)

    for ch in text.lower():
        if ch.isalpha() or ch.isnumeric():
            cur += ch
        else:
            emit()
            cur = ""
    emit()
    return terms


# Строим обратный индекс: term -> [(номер куска, сколько раз встретился)].
postings = {}
doc_len = []
for i, c in enumerate(chunks):
    terms = analyze(c)
    doc_len.append(len(terms))
    tf = {}
    for t in terms:
        tf[t] = tf.get(t, 0) + 1
    for t, n in tf.items():
        postings.setdefault(t, []).append((i, n))
avg_len = sum(doc_len) / len(chunks)


def search(query, k1=1.5, b=0.75):
    """Поиск BM25."""
    N = len(chunks)
    scores = [0.0] * len(chunks)
    for term in set(analyze(query)):
        if term not in postings:
            continue
        lst = postings[term]
        df = len(lst)
        idf = math.log(1.0 + (N - df + 0.5) / (df + 0.5))   # редкое слово важнее
        for doc, tf in lst:
            dl = doc_len[doc]
            denom = tf + k1 * (1 - b + b * dl / avg_len)    # нормировка длины
            scores[doc] += idf * (tf * (k1 + 1)) / denom
    hits = [(doc, s) for doc, s in enumerate(scores) if s > 0]
    return sorted(hits, key=lambda hit: hit[1], reverse=True)


query = "как пчёлы делают мёд"
words = ", ".join(f'"{t}"' for t in sorted(set(analyze(query))))
print(f'Запрос: "{query}"')
print(f"Релевантные слова запроса: [{words}]")
print("\nРанжирование кусков по BM25:")
for doc, score in search(query):
    print(f"  [{score:.3f}]  {chunks[doc]}")
