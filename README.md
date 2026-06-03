<h1 align="center">🧠 Build a Tiny LLM From Scratch</h1>

<p align="center">
  <b>Understand how ChatGPT actually works — by building and training a miniature one yourself, in plain Python.</b>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white">
  <img alt="NumPy" src="https://img.shields.io/badge/Built%20with-NumPy%20only-013243?logo=numpy&logoColor=white">
  <img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-green.svg">
  <img alt="Level" src="https://img.shields.io/badge/Level-Beginner%20friendly-success">
  <img alt="No ML background" src="https://img.shields.io/badge/Prereqs-none-blue">
</p>

<p align="center">
  📖 <a href="https://salmanmik.github.io/tiny-llm-from-scratch/textbook/"><b>Read the interactive textbook online »</b></a>
</p>

---

This repository is a complete, **beginner-friendly course** that teaches you how large
language models (LLMs) like ChatGPT work — by building one from the ground up, one small
runnable step at a time, in nothing but [NumPy](https://numpy.org/).

You do **not** need any machine-learning background. If you can read simple Python and run a
command in a terminal, you can do this. By the last step you will have **built _and trained_
a real miniature GPT** — with the gradient math verified — and you'll be able to point at any
part of ChatGPT's architecture and say *"I know what that does, because I built it."*

## ✨ What makes this different

- **You train a real model.** The final step implements backpropagation *by hand* in NumPy (no PyTorch magic) and trains the full transformer until gibberish becomes grammar.
- **Every line is explained.** A polished, illustrated [textbook](https://salmanmik.github.io/tiny-llm-from-scratch/textbook/) walks beside the code — plain English, analogies, and every piece of jargon decoded.
- **It actually runs on a laptop.** One dependency. Each step is a single file you run and watch.

## 🚀 Quick start

```bash
# 1. clone
git clone https://github.com/salmanmik/tiny-llm-from-scratch.git
cd tiny-llm-from-scratch

# 2. install the one dependency
pip3 install -r requirements.txt

# 3. read a chapter of the textbook, then run its file
cd code
python3 step1_tokenizer.py        # text  ->  numbers
python3 step3_bigram_train.py     # a model that LEARNS (watch the loss drop!)
python3 step8_train_tiny_gpt.py   # TRAIN the full GPT (~1-2 min)
```

> 💡 Open `textbook/index.html` in any browser to read it locally, or use the
> [online version](https://salmanmik.github.io/tiny-llm-from-scratch/textbook/).

## 🗺️ The learning path

| Step | File | Question it answers | Big idea |
|:---:|---|---|---|
| 1 | `step1_tokenizer.py` | How does a computer read text? | Tokenization: text → ID numbers |
| 2 | `step2_embeddings.py` | How does it know words have meaning? | Embeddings: words → vectors |
| 3 | `step3_bigram_train.py` | How does a model *learn*? | The guess → measure error → nudge loop |
| 4 | `step4_attention.py` | How does it understand context? | Attention (Query, Key, Value) |
| 5 | `step5_multihead_positional.py` | How does it see many patterns & word order? | Multi-head attention + position |
| 6 | `step6_transformer_block.py` | What's the repeatable building block? | The transformer block |
| 7 | `step7_tiny_gpt.py` | What does the whole thing look like? | A complete tiny GPT (forward pass) |
| 8 | `step8_train_tiny_gpt.py` | How does the *whole* model learn? | Backpropagation + Adam — train it for real |

## 👀 What you'll see

Running the final step trains the full transformer end to end. The hand-written gradients are
verified, the loss collapses, and the once-random model starts writing grammatical sentences:

```text
Gradient check: worst relative error = 2.86e-07   ← backprop is mathematically correct

step    0   loss = 2.521
step 2000   loss = 0.181

BEFORE:  the sat dog log the the log the mat log sat     ← gibberish
AFTER:   dog sat on the log . the cat ran to the         ← real grammar
```

## 📂 Repository layout

```
tiny-llm-from-scratch/
├── README.md
├── LICENSE
├── requirements.txt              # just NumPy
├── textbook/
│   └── index.html                # the illustrated textbook (13 chapters)
└── code/
    ├── step1_tokenizer.py             text  -> numbers
    ├── step2_embeddings.py            numbers -> meaning (vectors)
    ├── step3_bigram_train.py          a model that ACTUALLY learns
    ├── step4_attention.py             attention: using context
    ├── step5_multihead_positional.py  many viewpoints + word order
    ├── step6_transformer_block.py     the repeatable building block
    ├── step7_tiny_gpt.py              the whole tiny GPT, end to end
    └── step8_train_tiny_gpt.py        TRAIN the full GPT (real backprop!)
```

## 🙏 Acknowledgements

Inspired by the [algo.monster "Build a (Tiny) LLM from Scratch"](https://algo.monster/courses/llm/llm_course_introduction)
curriculum, Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT), and the paper that
started it all, [*"Attention Is All You Need"*](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017).

## 📜 License

[MIT](LICENSE) — free to use, learn from, and share.
