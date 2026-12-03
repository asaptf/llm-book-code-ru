# Глава 19. Открываем настоящую модель: параметры DeepSeek-V3 по её конфигурации.
#
# Та же арифметика, что в ch16_paramcount.py, но для модели на 671 млрд параметров.
# Числа взяты из опубликованного config.json и технического отчёта DeepSeek-V3.
# Скачивать веса не нужно: считаем по размерам матриц.
#
# 1) Сколько параметров всего и сколько работает на одном токене (смесь экспертов).
# 2) Сколько памяти занимают веса при разной разрядности.
# 3) Сколько весит KV-кэш при обычном внимании и при сжатом (MLA).
#
# Запуск:
#     python3 ch19_deepseek.py

# --- Конфигурация DeepSeek-V3 (config.json) ---
vocab = 129_280          # словарь
d = 7168                 # ширина вектора (hidden_size)
layers = 61              # слоёв трансформера
dense_layers = 3         # первые три слоя с обычным FFN, остальные со смесью экспертов
dense_hidden = 18_432    # ширина обычного FFN
expert_hidden = 2048     # ширина FFN одного эксперта
routed_experts = 256     # экспертов, из которых выбирает маршрутизатор
shared_experts = 1       # общий эксперт работает на каждом токене
active_experts = 8       # сколько выбранных экспертов работает на токене
heads = 128              # голов внимания
q_rank = 1536            # сжатие запроса (MLA)
kv_rank = 512            # сжатие ключей и значений (MLA)
head_dim = 128           # размер головы для ключа/запроса и для значения
rope_dim = 64            # часть головы с позиционным кодированием RoPE

# Наша мини-GPT из главы 16 — для сравнения.
mini_gpt = 814_848


def linear(in_dim, out_dim):     # без смещений
    return in_dim * out_dim


def ffn(hidden):                 # SwiGLU: три матрицы вместо двух
    return 3 * linear(d, hidden)


# Внимание MLA: запрос и пара «ключ-значение» проходят через узкие проекции.
attention = (
    linear(d, q_rank) + q_rank                                # сжать запрос (+ нормировка)
    + linear(q_rank, heads * (head_dim + rope_dim))           # развернуть запрос по головам
    + linear(d, kv_rank + rope_dim) + kv_rank                 # сжать ключ и значение (+ нормировка)
    + linear(kv_rank, heads * (head_dim + head_dim))          # развернуть ключи и значения
    + linear(heads * head_dim, d)                             # выходная проекция
)
norms = 2 * d                                                 # две нормировки на слой

expert = ffn(expert_hidden)
router = linear(d, routed_experts) + routed_experts   # оценки экспертов + поправки балансировки
moe_all = (routed_experts + shared_experts) * expert + router
moe_active = (active_experts + shared_experts) * expert + router
moe_layers = layers - dense_layers

embeddings = 2 * vocab * d   # таблица токенов на входе и голова логитов на выходе
common = embeddings + layers * (attention + norms) + dense_layers * ffn(dense_hidden) + d
total = common + moe_layers * moe_all
active = common + moe_layers * moe_active
per_token = active - vocab * d + d   # из входной таблицы токен берёт одну строку


def billions(n):
    return f"{n / 1e9:.1f}"


print("1) Параметры DeepSeek-V3:")
print(f"  внимание (MLA), один слой: {attention}")
print(f"  один эксперт:              {expert}")
print(f"  слой со смесью экспертов:  {moe_all} (все {routed_experts + shared_experts} экспертов)")
print(f"  всего:                     {billions(total)} млрд")
print(f"  работает на одном токене:  {billions(active)} млрд ({100 * active / total:.1f}%)")
print(f"  это больше нашей мини-GPT из главы 16 в {total // mini_gpt} раз")

print(f"\n2) Память под веса (все {billions(total)} млрд должны лежать в памяти):")
for name, nbytes in [("bf16", 2.0), ("fp8 ", 1.0), ("int4", 0.5)]:
    all_gb = total * nbytes / 1e9
    read = per_token * nbytes / 1e9
    print(f"  {name}: {all_gb:5.0f} ГБ весов, на шаг одного запроса нужно ≈ {read:4.1f} ГБ")

# KV-кэш: что модель хранит о каждом прочитанном токене, чтобы не пересчитывать.
mha_per_token = layers * 2 * heads * head_dim        # обычное внимание: K и V всех голов
mla_per_token = layers * (kv_rank + rope_dim)        # MLA: сжатый вектор и кусок RoPE
context = 128 * 1024                                 # 128 тыс. токенов контекста


def gib(numbers):
    return f"{numbers * 2 / 1_073_741_824:.1f}"


print("\n3) KV-кэш на один токен, чисел (в bf16 по 2 байта):")
print(f"  обычное внимание (K и V по 128 на голову): {mha_per_token}")
print(f"  MLA:                                       {mla_per_token} (в {mha_per_token / mla_per_token:.0f} раз меньше)")
print(f"  на {context} токенов: {gib(mha_per_token * context)} ГиБ против {gib(mla_per_token * context)} ГиБ")
