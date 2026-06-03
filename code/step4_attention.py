"""
=============================================================
STEP 4 — ATTENTION: how a model uses CONTEXT
=============================================================

The bigram model (Step 3) only looked at one word. But meaning depends on
context. In "the river BANK" vs "the money BANK", the word "bank" means two
different things -- and the clue is an *earlier* word.

ATTENTION is the mechanism that lets each word look back at the other words
and pull in the information it needs. It is THE key invention behind modern
LLMs (the famous 2017 paper is literally titled "Attention Is All You Need").

THE LIBRARY ANALOGY (Query, Key, Value):
  - Every word writes a QUERY: "here's what I'm looking for."
  - Every word also writes a KEY: "here's what I'm about."
  - We match each Query against all Keys to see who is relevant.
  - We then pull in the VALUE (actual content) of the relevant words.

This file implements ONE attention head from scratch with NumPy and prints
the attention weights so you can literally see which words attend to which.

HOW TO RUN:
    python3 step4_attention.py
"""

import numpy as np

np.random.seed(0)


def softmax(x):
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def self_attention(X, Wq, Wk, Wv, causal=True):
    """
    X  : (T, d)  -> T words, each a d-dimensional vector (its current meaning)
    Wq, Wk, Wv : the LEARNABLE matrices that produce Queries, Keys, Values.
    causal: if True, a word may only look at itself and earlier words
            (never the future) -- this is what makes it able to GENERATE text.
    """
    Q = X @ Wq            # (T, d) each word's "what I'm looking for"
    K = X @ Wk            # (T, d) each word's "what I am"
    V = X @ Wv            # (T, d) each word's "content to share"

    d = Q.shape[1]
    # How well does each query match each key? (dot product = similarity)
    scores = Q @ K.T / np.sqrt(d)   # (T, T); divide by sqrt(d) to keep stable

    if causal:
        # Hide the future: set scores for "later" words to -infinity so that
        # after softmax they become 0 (a word can't see words after it).
        mask = np.triu(np.ones((scores.shape[0], scores.shape[0]), dtype=bool), k=1)
        scores[mask] = -np.inf

    weights = softmax(scores)       # (T, T) each row sums to 1 = attention mix
    output = weights @ V            # blend the Values using those weights
    return output, weights


if __name__ == "__main__":
    sentence = ["the", "cat", "sat", "on", "mat"]
    T = len(sentence)
    d = 4  # size of each word vector (tiny, for readability)

    # Pretend these are the words' current meaning vectors (random here;
    # in a real model they come from the embeddings of Step 2).
    X = np.random.randn(T, d)

    # The learnable matrices (random here; a real model trains them).
    Wq = np.random.randn(d, d)
    Wk = np.random.randn(d, d)
    Wv = np.random.randn(d, d)

    output, weights = self_attention(X, Wq, Wk, Wv, causal=True)

    print("ATTENTION WEIGHTS (each row: how much that word looks at each other word)")
    print("Reading a row left-to-right shows where that word's attention went.\n")
    header = "          " + "  ".join(f"{w:>5s}" for w in sentence)
    print(header)
    for i, w in enumerate(sentence):
        row = "  ".join(f"{weights[i, j]:5.2f}" for j in range(T))
        print(f"   {w:>6s}   {row}")
    print()
    print("Notice the upper-right is all 0.00 -- that's the causal mask:")
    print("each word can only attend to itself and the words BEFORE it,")
    print("never the future. That is what lets the model generate left-to-right.")
    print()
    print("KEY IDEA: attention = a smart weighted average. Each word builds a new")
    print("version of itself by mixing in information from the words it cares about.")
