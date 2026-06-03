"""
=============================================================
STEP 8 — TEACHING THE FULL TRANSFORMER (real backpropagation)
=============================================================

In Step 7 we built the complete tiny GPT but never trained it, so it produced
gibberish. This file fixes that: it implements the SAME training loop from
Step 3 (guess -> measure loss -> nudge) but now for the WHOLE transformer --
embeddings, attention, feed-forward, layer norm, the lot.

To "nudge" thousands of numbers correctly we need the gradient for every one of
them. Computing those gradients by hand, layer by layer, working backwards from
the loss, is called BACKPROPAGATION. It is the engine inside every deep-learning
library (PyTorch, TensorFlow). Here we write it ourselves, in plain NumPy, so you
can see there is no magic -- just the chain rule applied carefully.

We also add ADAM, a smarter version of "nudge" that adapts the step size for
each parameter. It is what real models use; it makes training fast and stable.

To PROVE our hand-written gradients are correct, we run a "gradient check":
we compare them against gradients estimated by brute force (wiggle each number
a tiny bit and see how the loss changes). If they match, the math is right.

HOW TO RUN:
    python3 step8_train_tiny_gpt.py
(Training takes roughly 1-2 minutes. Watch the loss fall and the text improve.)
"""

import numpy as np

np.random.seed(1234)


# ===========================================================================
# SMALL MATH HELPERS (each with the forward calc and, where needed, backward)
# ===========================================================================
def softmax(x):
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def positional_encoding(T, d):
    pos = np.arange(T)[:, None]
    i = np.arange(d)[None, :]
    angle = pos / np.power(10000, (2 * (i // 2)) / d)
    pe = np.zeros((T, d))
    pe[:, 0::2] = np.sin(angle[:, 0::2])
    pe[:, 1::2] = np.cos(angle[:, 1::2])
    return pe


def gelu(x):
    """GELU activation (tanh approximation)."""
    c = np.sqrt(2 / np.pi)
    return 0.5 * x * (1 + np.tanh(c * (x + 0.044715 * x ** 3)))


def gelu_grad(x):
    """Derivative of the GELU above -- needed to push gradients back through it."""
    c = np.sqrt(2 / np.pi)
    u = c * (x + 0.044715 * x ** 3)
    t = np.tanh(u)
    du = c * (1 + 3 * 0.044715 * x ** 2)
    return 0.5 * (1 + t) + 0.5 * x * (1 - t ** 2) * du


def layernorm_forward(x, eps=1e-5):
    """Normalize each row to mean 0, variance 1. Returns output + a cache."""
    mu = x.mean(axis=-1, keepdims=True)
    xc = x - mu
    var = (xc ** 2).mean(axis=-1, keepdims=True)
    std = np.sqrt(var + eps)
    y = xc / std
    return y, (y, std)


def layernorm_backward(dy, cache):
    """Push a gradient back through layer norm (parameter-free version)."""
    y, std = cache
    d = dy.shape[-1]
    dmean = dy.mean(axis=-1, keepdims=True)
    dy_y_mean = (dy * y).mean(axis=-1, keepdims=True)
    return (dy - dmean - y * dy_y_mean) / std


# ===========================================================================
# THE MODEL: parameters live in one dict so the optimizer can loop over them.
# ===========================================================================
def init_params(vocab_size, d, n_blocks, hidden):
    r = np.random.randn
    p = {
        "emb": r(vocab_size, d) * 0.1,
        "unemb": r(d, vocab_size) * 0.1,
    }
    for b in range(n_blocks):
        p[f"Wq{b}"] = r(d, d) * 0.1
        p[f"Wk{b}"] = r(d, d) * 0.1
        p[f"Wv{b}"] = r(d, d) * 0.1
        p[f"W1{b}"] = r(d, hidden) * (1 / np.sqrt(d))
        p[f"b1{b}"] = np.zeros(hidden)
        p[f"W2{b}"] = r(hidden, d) * (1 / np.sqrt(hidden))
        p[f"b2{b}"] = np.zeros(d)
    return p


def loss_and_grads(params, ids, targets, n_blocks):
    """
    FORWARD pass (compute prediction + loss) then BACKWARD pass (compute the
    gradient for every parameter). Returns (loss, grads-dict).

    ids     : (T,) the input token ids
    targets : (T,) the correct next token at each position
    """
    T = len(ids)
    d = params["emb"].shape[1]
    cache = {}

    # ---------------- FORWARD ----------------
    x = params["emb"][ids] + positional_encoding(T, d)   # embed + position
    cache["ids"] = ids

    for b in range(n_blocks):
        # --- attention sub-layer ---
        ln1, c_ln1 = layernorm_forward(x)
        Q = ln1 @ params[f"Wq{b}"]
        K = ln1 @ params[f"Wk{b}"]
        V = ln1 @ params[f"Wv{b}"]
        scores = Q @ K.T / np.sqrt(d)
        scores[np.triu(np.ones((T, T), dtype=bool), k=1)] = -np.inf  # causal mask
        A = softmax(scores)
        attn = A @ V
        x1 = x + attn                                   # residual shortcut

        # --- feed-forward sub-layer ---
        ln2, c_ln2 = layernorm_forward(x1)
        h_pre = ln2 @ params[f"W1{b}"] + params[f"b1{b}"]
        h = gelu(h_pre)
        ff = h @ params[f"W2{b}"] + params[f"b2{b}"]
        x = x1 + ff                                     # residual shortcut

        # stash everything the backward pass will need for this block
        cache[b] = (ln1, c_ln1, Q, K, V, A, x1, ln2, c_ln2, h_pre, h)

    xf, c_lnf = layernorm_forward(x)                    # final layer norm
    logits = xf @ params["unemb"]                       # scores per word
    probs = softmax(logits)

    # cross-entropy loss (how surprised the model is by the true next words)
    loss = -np.mean(np.log(probs[np.arange(T), targets] + 1e-9))

    # ---------------- BACKWARD ----------------
    g = {k: np.zeros_like(v) for k, v in params.items()}

    dlogits = probs.copy()
    dlogits[np.arange(T), targets] -= 1
    dlogits /= T

    g["unemb"] += xf.T @ dlogits
    dxf = dlogits @ params["unemb"].T
    dx = layernorm_backward(dxf, c_lnf)                 # back through final LN

    for b in reversed(range(n_blocks)):
        ln1, c_ln1, Q, K, V, A, x1, ln2, c_ln2, h_pre, h = cache[b]

        # feed-forward sub-layer (x = x1 + ff)
        dff = dx                                        # residual: grad flows both ways
        g[f"W2{b}"] += h.T @ dff
        g[f"b2{b}"] += dff.sum(axis=0)
        dh = dff @ params[f"W2{b}"].T
        dh_pre = dh * gelu_grad(h_pre)
        g[f"W1{b}"] += ln2.T @ dh_pre
        g[f"b1{b}"] += dh_pre.sum(axis=0)
        dln2 = dh_pre @ params[f"W1{b}"].T
        dx = dx + layernorm_backward(dln2, c_ln2)       # + residual path

        # attention sub-layer (x1 = x + attn)
        dattn = dx
        dA = dattn @ V.T
        dV = A.T @ dattn
        # softmax backward (row-wise)
        dscores = A * (dA - (dA * A).sum(axis=-1, keepdims=True))
        dscores /= np.sqrt(d)
        dQ = dscores @ K
        dK = dscores.T @ Q
        g[f"Wq{b}"] += ln1.T @ dQ
        g[f"Wk{b}"] += ln1.T @ dK
        g[f"Wv{b}"] += ln1.T @ dV
        dln1 = dQ @ params[f"Wq{b}"].T + dK @ params[f"Wk{b}"].T + dV @ params[f"Wv{b}"].T
        dx = dx + layernorm_backward(dln1, c_ln1)       # + residual path

    # embedding (position encoding is a constant, so no gradient there)
    np.add.at(g["emb"], ids, dx)

    return loss, g


# ===========================================================================
# GRADIENT CHECK: prove the hand-written backward pass is correct.
# Wiggle a few parameters by a tiny amount and confirm the measured change in
# loss matches what our analytic gradient predicted.
# ===========================================================================
def gradient_check(params, ids, targets, n_blocks):
    _, grads = loss_and_grads(params, ids, targets, n_blocks)
    eps = 1e-5
    worst = 0.0
    rng = np.random.default_rng(0)
    for name in ["emb", "unemb", "Wq0", "W10", "Wv1", "W21"]:
        P = params[name]
        for _ in range(4):  # check a few random entries of each
            idx = tuple(rng.integers(0, s) for s in P.shape)
            orig = P[idx]
            P[idx] = orig + eps
            lp, _ = loss_and_grads(params, ids, targets, n_blocks)
            P[idx] = orig - eps
            lm, _ = loss_and_grads(params, ids, targets, n_blocks)
            P[idx] = orig
            numerical = (lp - lm) / (2 * eps)
            analytic = grads[name][idx]
            denom = max(1e-9, abs(numerical) + abs(analytic))
            rel = abs(numerical - analytic) / denom
            worst = max(worst, rel)
    return worst


# ===========================================================================
# ADAM OPTIMIZER: a smarter "nudge" that adapts the step size per parameter.
# ===========================================================================
class Adam:
    def __init__(self, params, lr=0.01, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for k in params:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grads[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * grads[k] ** 2
            mhat = self.m[k] / (1 - self.b1 ** self.t)
            vhat = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


# ===========================================================================
# TEXT GENERATION (forward pass only) using the trained parameters.
# ===========================================================================
def forward_logits(params, ids, n_blocks):
    T = len(ids)
    d = params["emb"].shape[1]
    x = params["emb"][ids] + positional_encoding(T, d)
    for b in range(n_blocks):
        ln1, _ = layernorm_forward(x)
        Q, K, V = ln1 @ params[f"Wq{b}"], ln1 @ params[f"Wk{b}"], ln1 @ params[f"Wv{b}"]
        scores = Q @ K.T / np.sqrt(d)
        scores[np.triu(np.ones((T, T), dtype=bool), k=1)] = -np.inf
        x1 = x + softmax(scores) @ V
        ln2, _ = layernorm_forward(x1)
        x = x1 + (gelu(ln2 @ params[f"W1{b}"] + params[f"b1{b}"]) @ params[f"W2{b}"] + params[f"b2{b}"])
    xf, _ = layernorm_forward(x)
    return xf @ params["unemb"]


def generate(params, start_ids, n_new, n_blocks, max_ctx, temperature=0.8):
    ids = list(start_ids)
    for _ in range(n_new):
        logits = forward_logits(params, ids[-max_ctx:], n_blocks)
        probs = softmax(logits[-1] / temperature)
        ids.append(int(np.random.choice(len(probs), p=probs)))
    return ids


# ===========================================================================
# MAIN: data -> gradient check -> train -> generate
# ===========================================================================
if __name__ == "__main__":
    # ---- data (same patterned corpus as Step 3, so we can read the results) ----
    base = (
        "the cat sat on the mat . "
        "the dog sat on the log . "
        "the cat ran to the dog . "
        "the dog ran to the cat . "
    )
    corpus = base * 30
    words = corpus.split()
    vocab = sorted(set(words))
    V = len(vocab)
    stoi = {w: i for i, w in enumerate(vocab)}
    itos = {i: w for i, w in enumerate(vocab)}
    data = np.array([stoi[w] for w in words])

    # cut the stream into overlapping training windows
    T = 8                                    # context length
    X, Y = [], []
    for i in range(len(data) - T - 1):
        X.append(data[i:i + T])
        Y.append(data[i + 1:i + T + 1])     # targets = inputs shifted by one
    X, Y = np.array(X), np.array(Y)

    # ---- model ----
    n_blocks, d, hidden = 2, 32, 64
    params = init_params(V, d, n_blocks, hidden)
    n_params = sum(v.size for v in params.values())
    print(f"Vocabulary: {V} words | context: {T} | blocks: {n_blocks} | "
          f"parameters: {n_params:,}\n")

    # ---- prove the gradients are correct BEFORE training ----
    err = gradient_check(params, X[0], Y[0], n_blocks)
    print(f"Gradient check: worst relative error = {err:.2e}", end="  ")
    print("OK (hand-written backprop matches brute force).\n" if err < 1e-4
          else "WARNING: gradients look off.\n")

    print("BEFORE training:")
    out = generate(params, [stoi["the"]], 10, n_blocks, T)
    print("  ", " ".join(itos[i] for i in out), "\n")

    # ---- the training loop: guess -> measure loss -> nudge (with Adam) ----
    opt = Adam(params, lr=0.01)
    batch = 32
    rng = np.random.default_rng(7)
    for step in range(2001):
        idx = rng.integers(0, len(X), size=batch)
        total_loss = 0.0
        grads = {k: np.zeros_like(v) for k, v in params.items()}
        for j in idx:                                   # accumulate over the batch
            loss, g = loss_and_grads(params, X[j], Y[j], n_blocks)
            total_loss += loss
            for k in grads:
                grads[k] += g[k] / batch
        opt.step(params, grads)
        if step % 250 == 0:
            print(f"step {step:4d}   loss = {total_loss / batch:.3f}")

    # ---- see what it learned ----
    print("\nAFTER training (now it follows the grammar it saw):")
    for seed in ["the", "cat", "dog"]:
        out = generate(params, [stoi[seed]], 10, n_blocks, T, temperature=0.6)
        print(f"  start '{seed}': {' '.join(itos[i] for i in out)}")

    print("\nKEY IDEA: this is the FULL transformer from Step 7, now actually")
    print("trained by backpropagation -- the same guess/measure/nudge loop from")
    print("Step 3, scaled to thousands of parameters. ChatGPT is this exact")
    print("process scaled to hundreds of billions of parameters and the whole web.")
