"""
=============================================================
STEP 5 — MULTI-HEAD ATTENTION + POSITION
=============================================================

Two upgrades to the single attention head from Step 4.

(A) MULTI-HEAD ATTENTION
    One attention head learns ONE kind of relationship (say, "which noun does
    this verb belong to?"). But language has many relationships at once
    (grammar, subject, tense, tone...). So we run several heads IN PARALLEL,
    each free to focus on something different, then glue their answers together.
    Think of it as a panel of specialists, each reading the sentence their
    own way, then combining notes.

(B) POSITIONAL ENCODING
    Attention by itself is "order-blind": it would treat
        "dog bites man"  and  "man bites dog"
    as the same bag of words. That's clearly wrong. So before attention we ADD
    a small position signal to each word vector that says "I am word #0",
    "I am word #1", etc. Now the model can tell order apart.

HOW TO RUN:
    python3 step5_multihead_positional.py
"""

import numpy as np

np.random.seed(1)


def softmax(x):
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def positional_encoding(T, d):
    """Create a unique, smooth 'where am I' signal for each position 0..T-1.

    Uses sine and cosine waves of different frequencies -- the classic recipe
    from the original Transformer paper. You don't need the math; just know
    every position gets its own distinctive fingerprint we ADD to the word.
    """
    pos = np.arange(T)[:, None]                  # (T, 1)
    i = np.arange(d)[None, :]                     # (1, d)
    angle = pos / np.power(10000, (2 * (i // 2)) / d)
    pe = np.zeros((T, d))
    pe[:, 0::2] = np.sin(angle[:, 0::2])          # even dimensions: sine
    pe[:, 1::2] = np.cos(angle[:, 1::2])          # odd dimensions: cosine
    return pe


def attention_head(X, Wq, Wk, Wv):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    d = Q.shape[1]
    scores = Q @ K.T / np.sqrt(d)
    mask = np.triu(np.ones_like(scores, dtype=bool), k=1)
    scores[mask] = -np.inf
    return softmax(scores) @ V


def multi_head_attention(X, heads):
    """Run several heads, then concatenate their outputs side by side."""
    outputs = [attention_head(X, Wq, Wk, Wv) for (Wq, Wk, Wv) in heads]
    return np.concatenate(outputs, axis=-1)


if __name__ == "__main__":
    sentence = ["the", "cat", "sat", "on", "mat"]
    T, d = len(sentence), 4

    # ---- Positional encoding demo ----
    word_vectors = np.random.randn(T, d)
    pe = positional_encoding(T, d)
    X = word_vectors + pe   # <-- add position info INTO the word vectors

    print("POSITIONAL ENCODING (each position gets a unique fingerprint):")
    for t in range(T):
        print(f"   position {t} ('{sentence[t]}') -> {np.round(pe[t], 2)}")
    print()

    # ---- Multi-head attention demo ----
    n_heads, head_dim = 2, d
    heads = []
    for _ in range(n_heads):
        heads.append((
            np.random.randn(d, head_dim),
            np.random.randn(d, head_dim),
            np.random.randn(d, head_dim),
        ))

    out = multi_head_attention(X, heads)
    print(f"Ran {n_heads} attention heads in parallel.")
    print(f"Each head output shape: ({T}, {head_dim}).")
    print(f"After gluing them together: {out.shape}  <- (words, heads*head_dim)")
    print()
    print("KEY IDEA: multiple heads = multiple viewpoints learned at once;")
    print("positional encoding = the model finally knows word ORDER.")
