"""
=============================================================
STEP 2 — EMBEDDINGS: Giving words *meaning* as vectors
=============================================================

In Step 1 we turned words into single ID numbers (cat=0, dog=1, ...).
But an ID number is meaningless: it does NOT say that "cat" and "dog"
are similar, while "cat" and "Tuesday" are not.

To capture meaning, we represent each word as a LIST of numbers
(called a "vector" or an "embedding"), for example:

    cat -> [0.9, 0.1, 0.8]
    dog -> [0.8, 0.2, 0.9]   <- close to cat (both pets)
    car -> [0.1, 0.9, 0.1]   <- far from cat (not a pet)

Each number is a tiny dimension of "meaning". We never decide these numbers
by hand -- during TRAINING the model adjusts them until similar words end up
with similar vectors. Here we just set them up and measure similarity.

HOW TO RUN:
    python3 step2_embeddings.py
"""

import numpy as np  # numpy = a library for fast math on lists of numbers


def cosine_similarity(a, b):
    """Returns a number from -1 to 1. Higher = more similar direction.

    This is just the angle between two arrows (vectors). Two arrows pointing
    the same way -> 1.0. Pointing opposite ways -> -1.0. Unrelated -> near 0.
    """
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


if __name__ == "__main__":
    # Our vocabulary (4 words) and a hand-made "embedding table".
    # Each row is the vector for one word. (Real models LEARN these numbers.)
    vocab = ["cat", "dog", "car", "truck"]

    embeddings = np.array([
        [0.9, 0.1, 0.8],   # cat   -> "alive/pet"-ish
        [0.8, 0.2, 0.9],   # dog   -> "alive/pet"-ish
        [0.1, 0.9, 0.2],   # car   -> "machine/vehicle"-ish
        [0.2, 0.9, 0.1],   # truck -> "machine/vehicle"-ish
    ])

    print("Each word is now a vector (a list of numbers):")
    for word, vec in zip(vocab, embeddings):
        print(f"   {word:6s} -> {vec}")
    print()

    print("Now we MEASURE meaning by comparing vectors:")
    pairs = [("cat", "dog"), ("cat", "car"), ("car", "truck")]
    for w1, w2 in pairs:
        v1 = embeddings[vocab.index(w1)]
        v2 = embeddings[vocab.index(w2)]
        sim = cosine_similarity(v1, v2)
        verdict = "SIMILAR" if sim > 0.7 else "different"
        print(f"   similarity({w1}, {w2}) = {sim:.2f}  -> {verdict}")
    print()
    print("KEY IDEA: meaning = direction in space. Training nudges the numbers")
    print("so words used in similar ways point in similar directions.")
