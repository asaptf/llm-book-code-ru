# Глава 16. Сколько параметров в нашей мини-GPT — на чистом Python.
#
# Считаем число обучаемых весов по гиперпараметрам, повторяя структуру GPT.swift
# из репозитория. Помогает прочувствовать, из чего складывается размер модели
# (и проверить формулу ~12·d²·N из главы 11).
#
# Запуск:
#     python3 ch16_paramcount.py

# Гиперпараметры по умолчанию из Config.swift.
n_embd = 128
n_head = 4
n_layer = 4
block_size = 64
vocab_size = 65            # примерно столько уникальных символов в образце Шекспира
mlp_hidden = 4 * n_embd    # классическое ×4 расширение FFN


def linear(in_dim, out_dim, bias):
    """Линейный слой: in_dim*out_dim весов + (опционально) out_dim смещений."""
    return in_dim * out_dim + (out_dim if bias else 0)


layer_norm = 2 * n_embd   # обучаемые масштаб (γ) и сдвиг (β)

# Один блок трансформера (как в GPT.swift):
attn = 4 * linear(n_embd, n_embd, bias=False)   # Q, K, V и выходная проекция — без bias
mlp = linear(n_embd, mlp_hidden, bias=True) + linear(mlp_hidden, n_embd, bias=True)
block = layer_norm + attn + layer_norm + mlp    # ln1 + внимание + ln2 + FFN

# Вся модель:
token_emb = vocab_size * n_embd                  # таблица эмбеддингов токенов
pos_emb = block_size * n_embd                    # таблица эмбеддингов позиций
head = linear(n_embd, vocab_size, bias=False)    # проекция в логиты
total = token_emb + pos_emb + n_layer * block + layer_norm + head   # + финальный LayerNorm

print(f"Параметры мини-GPT (nEmbd={n_embd}, nLayer={n_layer}, nHead={n_head}, vocab={vocab_size}):")
print(f"  эмбеддинги токенов : {token_emb}")
print(f"  эмбеддинги позиций : {pos_emb}")
print(f"  один блок          : {block}  × {n_layer} слоя = {n_layer * block}")
print(f"  финальный LayerNorm: {layer_norm}")
print(f"  голова (logits)    : {head}")
print("  ─────────────")
print(f"  ВСЕГО: {total}  (≈ {total / 1e6:.2f} млн параметров)")
print("\nСравните: GPT-2 (small) — 124 млн, GPT-3 — 175 млрд. Наша — игрушечная, и это хорошо для учёбы.")
