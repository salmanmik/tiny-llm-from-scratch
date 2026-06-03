"""
=============================================================
STEP 3 — A MODEL THAT ACTUALLY LEARNS (the "aha!" moment)
=============================================================

So far nothing has *learned* anything. Now we build the simplest possible
language model that genuinely TRAINS itself and gets better -- a "bigram" model.

THE WHOLE IDEA OF AN LLM IN ONE SENTENCE:
    Look at the current word(s) and predict the next word.

A bigram model is the baby version: look at ONE current word, predict the next.

We will:
  1. Show it a small text.
  2. Let it guess the next word (badly at first -- it's random).
  3. Measure how wrong it is (this number is called the "LOSS").
  4. Nudge its numbers to be a little less wrong. Repeat thousands of times.
  5. Watch the loss drop and the generated text get more sensible.

This loop -- guess, measure error, nudge -- is EXACTLY how ChatGPT was trained.
The only difference is scale: more words, bigger model, more nudges.

HOW TO RUN:
    python3 step3_bigram_train.py
"""

import numpy as np

np.random.seed(42)  # makes the "random" numbers the same every run (repeatable)

# ---------------------------------------------------------------------------
# 1) DATA: a tiny, very repetitive corpus so patterns are easy to learn.
# ---------------------------------------------------------------------------
corpus = (
    "the cat sat on the mat . "
    "the dog sat on the log . "
    "the cat ran to the dog . "
    "the dog ran to the cat . "
) * 50  # repeat so the model sees each pattern many times

words = corpus.split()
vocab = sorted(set(words))
vocab_size = len(vocab)
stoi = {w: i for i, w in enumerate(vocab)}   # string -> id
itos = {i: w for i, w in enumerate(vocab)}   # id -> string
data = np.array([stoi[w] for w in words])    # the whole text as ID numbers

# Build training pairs: (current word x) -> (next word y)
x_ids = data[:-1]   # every word except the last
y_ids = data[1:]    # the word that follows each one


# ---------------------------------------------------------------------------
# 2) THE MODEL: one table of numbers, W, of shape (vocab_size, vocab_size).
#    Row i is the model's "score" for what comes after word i.
#    Bigger score = model thinks that next word is more likely.
# ---------------------------------------------------------------------------
W = np.random.randn(vocab_size, vocab_size) * 0.01  # start near zero (clueless)


def softmax(scores):
    """Turn raw scores into probabilities that add up to 1."""
    scores = scores - np.max(scores, axis=-1, keepdims=True)  # stability trick
    exp = np.exp(scores)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def generate(start_word, n=8):
    """Produce text by repeatedly predicting + sampling the next word."""
    out = [start_word]
    current = stoi[start_word]
    for _ in range(n):
        probs = softmax(W[current])              # probabilities for next word
        current = np.random.choice(vocab_size, p=probs)  # pick one
        out.append(itos[current])
    return " ".join(out)


# ---------------------------------------------------------------------------
# 3) TRAINING LOOP: guess -> measure error -> nudge.
# ---------------------------------------------------------------------------
print("BEFORE training (random, nonsense):")
print("  ", generate("the"))
print()

learning_rate = 1.0
N = len(x_ids)

for step in range(301):
    # FORWARD PASS: get the model's predicted probabilities for each example.
    logits = W[x_ids]            # shape (N, vocab_size): one score-row per example
    probs = softmax(logits)      # turn scores into probabilities

    # LOSS: how surprised is the model by the true next word? (cross-entropy)
    # If it gave the correct word high probability, surprise (loss) is low.
    correct_probs = probs[np.arange(N), y_ids]
    loss = -np.mean(np.log(correct_probs + 1e-9))

    # BACKWARD PASS (the "nudge" direction). For this simple model the gradient
    # is just: (predicted probabilities) minus (1 for the correct word).
    dlogits = probs.copy()
    dlogits[np.arange(N), y_ids] -= 1
    dlogits /= N

    # Accumulate the nudge into the rows that were actually used.
    dW = np.zeros_like(W)
    np.add.at(dW, x_ids, dlogits)

    # UPDATE: move the numbers a small step in the direction that lowers loss.
    W -= learning_rate * dW

    if step % 50 == 0:
        print(f"step {step:3d}   loss = {loss:.3f}")

print()
print("AFTER training (notice it now follows the patterns it saw):")
for seed in ["the", "cat", "dog"]:
    print(f"  start '{seed}': {generate(seed)}")
print()
print("KEY IDEA: the model learned, e.g., that 'cat' is usually followed by")
print("'sat' or 'ran', and '.' is followed by 'the'. It discovered these")
print("patterns purely from data -- nobody programmed the grammar by hand.")
print()
print("LIMITATION: a bigram only looks at ONE previous word, so it has no")
print("real memory. To understand longer context we need ATTENTION (Step 4).")
