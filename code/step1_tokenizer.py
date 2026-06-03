"""
=============================================================
STEP 1 — TOKENIZER: Turning text into numbers
=============================================================

A computer cannot do math on the word "cat". It can only do math on numbers.
So the very first thing every LLM does is convert text into numbers.

That job is called TOKENIZATION.

  text  --->  list of small pieces ("tokens")  --->  list of ID numbers

In this file we build the simplest possible tokenizer: one word = one token.
Real LLMs use a smarter version (called BPE) that splits on word *pieces*,
but the idea is identical. Start simple, understand it fully, then scale up.

HOW TO RUN:
    python3 step1_tokenizer.py
(You do not need to understand the code yet. Just run it and read the output.)
"""


class WordTokenizer:
    """A tokenizer that treats every space-separated word as one token."""

    def __init__(self, corpus_text):
        # 1) Find every UNIQUE word in our text. This set of words is the
        #    "vocabulary" -- the only words our model is allowed to know.
        words = corpus_text.split()
        unique_words = sorted(set(words))  # sorted() just makes it repeatable

        # 2) Give each word a number (its "ID"). And remember the reverse,
        #    so we can turn numbers back into words later.
        self.word_to_id = {word: i for i, word in enumerate(unique_words)}
        self.id_to_word = {i: word for i, word in enumerate(unique_words)}
        self.vocab_size = len(unique_words)

    def encode(self, text):
        """text  --->  list of ID numbers"""
        return [self.word_to_id[word] for word in text.split()]

    def decode(self, ids):
        """list of ID numbers  --->  text"""
        return " ".join(self.id_to_word[i] for i in ids)


# ----------------------------------------------------------------------
# DEMO: run this file to see tokenization happen.
# ----------------------------------------------------------------------
if __name__ == "__main__":
    corpus = "the cat sat on the mat the dog ran to the cat"

    tok = WordTokenizer(corpus)

    print("Our text:           ", corpus)
    print("Vocabulary size:    ", tok.vocab_size, "unique words")
    print("The vocabulary:     ", tok.word_to_id)
    print()

    sentence = "the cat ran"
    ids = tok.encode(sentence)
    print("Encode 'the cat ran' ->", ids)
    print("Decode", ids, "->", tok.decode(ids))
    print()
    print("KEY IDEA: from here on, the model only ever sees the numbers,")
    print("never the words. Everything an LLM does is math on these numbers.")
