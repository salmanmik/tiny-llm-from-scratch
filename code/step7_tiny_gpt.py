"""
=============================================================
STEP 7 — THE TINY GPT (the whole thing, end to end)
=============================================================

This file assembles EVERYTHING from Steps 1-6 into a complete miniature GPT
and runs it forward to predict and generate text. The full journey of one
token through the model:

   word id
     |  (1) EMBEDDING TABLE        -> turn id into a meaning vector
     |  (2) + POSITIONAL ENCODING  -> add "where am I in the sentence"
     |  (3) TRANSFORMER BLOCK x N  -> gather context + think (attention + FFN)
     |  (4) FINAL LAYER NORM
     |  (5) UNEMBEDDING (project to vocab) -> a score for every possible word
     |  (6) SOFTMAX               -> probabilities for the next word
     v
   pick the next word, append it, and repeat  (this is "autoregression")

This IS the architecture of GPT-2 / GPT-3 / ChatGPT. The only differences are
size (more blocks, bigger vectors, bigger vocabulary) and that real models are
TRAINED on trillions of words. Here the weights are random, so the *output* is
gibberish -- but every mechanical step is exactly right. (Step 3 already showed
you the training loop that would teach these weights to produce real language.)

HOW TO RUN:
    python3 step7_tiny_gpt.py
"""

import numpy as np

np.random.seed(123)


# ---- small reusable pieces (same as earlier steps) ------------------------
def softmax(x):
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def layer_norm(x, eps=1e-5):
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + eps)


def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def positional_encoding(T, d):
    pos = np.arange(T)[:, None]
    i = np.arange(d)[None, :]
    angle = pos / np.power(10000, (2 * (i // 2)) / d)
    pe = np.zeros((T, d))
    pe[:, 0::2] = np.sin(angle[:, 0::2])
    pe[:, 1::2] = np.cos(angle[:, 1::2])
    return pe


def attention(x, Wq, Wk, Wv):
    Q, K, V = x @ Wq, x @ Wk, x @ Wv
    d = Q.shape[1]
    scores = Q @ K.T / np.sqrt(d)
    scores[np.triu(np.ones_like(scores, dtype=bool), k=1)] = -np.inf
    return softmax(scores) @ V


def transformer_block(x, p):
    x = x + attention(layer_norm(x), p["Wq"], p["Wk"], p["Wv"])
    x = x + (gelu(layer_norm(x) @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"])
    return x


# ---- the model ------------------------------------------------------------
class TinyGPT:
    def __init__(self, vocab_size, d=16, n_blocks=2, hidden=64, max_len=32):
        self.d = d
        self.max_len = max_len
        r = np.random.randn
        # (1) embedding table: one learnable vector per word in the vocabulary
        self.embedding = r(vocab_size, d) * 0.1
        # (3) the stack of transformer blocks
        self.blocks = [{
            "Wq": r(d, d) * 0.1, "Wk": r(d, d) * 0.1, "Wv": r(d, d) * 0.1,
            "W1": r(d, hidden) * 0.1, "b1": np.zeros(hidden),
            "W2": r(hidden, d) * 0.1, "b2": np.zeros(d),
        } for _ in range(n_blocks)]
        # (5) unembedding: turns a meaning vector back into a score per word
        self.unembedding = r(d, vocab_size) * 0.1

    def forward(self, ids):
        """ids: list of token ids -> logits: a score for every next-word option."""
        T = len(ids)
        x = self.embedding[ids]                      # (1) ids -> vectors
        x = x + positional_encoding(T, self.d)        # (2) add position
        for block in self.blocks:                     # (3) think, layer by layer
            x = transformer_block(x, block)
        x = layer_norm(x)                             # (4) final clean-up
        logits = x @ self.unembedding                 # (5) vectors -> word scores
        return logits                                 # shape (T, vocab_size)

    def generate(self, ids, n_new, temperature=1.0):
        """Autoregression: predict next token, append, repeat."""
        ids = list(ids)
        for _ in range(n_new):
            logits = self.forward(ids[-self.max_len:])   # look at recent context
            probs = softmax(logits[-1] / temperature)    # (6) probs for next word
            nxt = np.random.choice(len(probs), p=probs)  # sample one
            ids.append(int(nxt))
        return ids


if __name__ == "__main__":
    # A tiny vocabulary so we can read the output.
    vocab = ["the", "cat", "dog", "sat", "ran", "on", "mat", "log", "to", "."]
    stoi = {w: i for i, w in enumerate(vocab)}
    itos = {i: w for i, w in enumerate(vocab)}

    model = TinyGPT(vocab_size=len(vocab), d=16, n_blocks=2, hidden=64)

    print("Model built. It contains these parts:")
    n_params = (model.embedding.size + model.unembedding.size +
                sum(sum(v.size for v in b.values()) for b in model.blocks))
    print(f"   vocabulary words : {len(vocab)}")
    print(f"   transformer blocks: {len(model.blocks)}")
    print(f"   total numbers (parameters) it could learn: {n_params:,}")
    print(f"   (GPT-3 has 175,000,000,000 of these. Same idea, more zeros.)\n")

    prompt = ["the", "cat"]
    prompt_ids = [stoi[w] for w in prompt]

    # One forward pass: show the predicted probabilities for the next word.
    logits = model.forward(prompt_ids)
    probs = softmax(logits[-1])
    print(f"Given the prompt '{' '.join(prompt)}', the model's next-word probabilities:")
    for w, p in sorted(zip(vocab, probs), key=lambda t: -t[1]):
        bar = "#" * int(p * 40)
        print(f"   {w:>4s} {p:5.2f} {bar}")
    print()

    # Full autoregressive generation.
    out_ids = model.generate(prompt_ids, n_new=10)
    print("Generated continuation (random weights -> expect gibberish):")
    print("   ", " ".join(itos[i] for i in out_ids))
    print()
    print("WHY GIBBERISH? Because we never trained the weights. Plug this exact")
    print("architecture into the training loop from Step 3 (scaled up), feed it")
    print("lots of text, and it would learn to produce fluent sentences --")
    print("that is, in one sentence, how ChatGPT was made.")
