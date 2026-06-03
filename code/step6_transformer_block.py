"""
=============================================================
STEP 6 — THE TRANSFORMER BLOCK (putting it together)
=============================================================

A "transformer block" is the repeatable Lego brick of every LLM. Stack a few
of these and you have a real model. Each block has four parts:

  1. ATTENTION        -> mix in context from other words (Steps 4-5)
  2. FEED-FORWARD     -> let each word "think" on its own with a small network
  3. RESIDUAL ("+")   -> add the block's input back to its output, so the
                          original information is never lost (a shortcut path)
  4. LAYER NORM       -> gently rescale the numbers so they stay well-behaved
                          and training stays stable

The standard recipe (used by GPT) is:
    x = x + attention(layernorm(x))      # context step, with a shortcut
    x = x + feedforward(layernorm(x))    # thinking step, with a shortcut

HOW TO RUN:
    python3 step6_transformer_block.py
"""

import numpy as np

np.random.seed(7)


def softmax(x):
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def layer_norm(x, eps=1e-5):
    """Rescale each word vector to have mean 0 and spread 1. Keeps numbers tame."""
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    return (x - mean) / (std + eps)


def gelu(x):
    """An 'activation function': adds gentle non-linearity so the network can
    learn curved, complex patterns instead of only straight-line ones."""
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def attention(x, Wq, Wk, Wv):
    Q, K, V = x @ Wq, x @ Wk, x @ Wv
    d = Q.shape[1]
    scores = Q @ K.T / np.sqrt(d)
    mask = np.triu(np.ones_like(scores, dtype=bool), k=1)
    scores[mask] = -np.inf
    return softmax(scores) @ V


def feed_forward(x, W1, b1, W2, b2):
    """A tiny 2-layer network applied to each word: expand, add non-linearity,
    shrink back. This is where a lot of the model's 'knowledge' is stored."""
    return gelu(x @ W1 + b1) @ W2 + b2


def transformer_block(x, params):
    # --- Part 1: attention sub-layer, with layer norm + residual shortcut ---
    a = attention(layer_norm(x), params["Wq"], params["Wk"], params["Wv"])
    x = x + a                      # the "+" is the residual shortcut

    # --- Part 2: feed-forward sub-layer, with layer norm + residual shortcut ---
    f = feed_forward(layer_norm(x), params["W1"], params["b1"], params["W2"], params["b2"])
    x = x + f
    return x


if __name__ == "__main__":
    T, d, hidden = 5, 8, 32   # 5 words, vectors of size 8, FFN hidden size 32
    x = np.random.randn(T, d)

    params = {
        "Wq": np.random.randn(d, d) * 0.1,
        "Wk": np.random.randn(d, d) * 0.1,
        "Wv": np.random.randn(d, d) * 0.1,
        "W1": np.random.randn(d, hidden) * 0.1, "b1": np.zeros(hidden),
        "W2": np.random.randn(hidden, d) * 0.1, "b2": np.zeros(d),
    }

    print("Input  shape:", x.shape, " (5 words, each an 8-number vector)")
    out = transformer_block(x, params)
    print("Output shape:", out.shape, " (same shape -> blocks can be stacked!)")
    print()
    print("Because input and output have the SAME shape, we can feed the output")
    print("of one block straight into the next. GPT-2 stacks 12 of these;")
    print("the biggest models stack 100+. Our tiny model (Step 7) stacks 2.")
    print()
    print("KEY IDEA: one block = 'gather context, then think', wrapped in two")
    print("safety features (residual shortcut + layer norm) that make deep")
    print("stacks trainable.")
