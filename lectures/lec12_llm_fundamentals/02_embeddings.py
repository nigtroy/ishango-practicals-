"""Lecture 12, slides 10-12: word embeddings and analogies. King - Man + Woman = ?

Run:  uv run --group llm python lectures/lec12_llm_fundamentals/02_embeddings.py
First run downloads ~128 MB of GloVe vectors (cached in ~/gensim-data afterwards).
"""

# %% 1. Load pre-trained GloVe embeddings: 400,000 words, 100 numbers each
import gensim.downloader as api
import numpy as np

np.set_printoptions(precision=2, suppress=True)
glove = api.load("glove-wiki-gigaword-100")

print(f"{len(glove.key_to_index):,} words x {glove.vector_size} dims")
print("'cats' ->", glove["cats"][:8], "...")  # slide 10: a word is just a row of numbers

# %% 2. An embedding table is a lookup: word -> row index -> vector
E = glove.vectors  # (400000, 100) matrix, the "embedding table"
idx = glove.key_to_index["cats"]
print(f"\n'cats' is row {idx}; same vector:", np.allclose(E[idx], glove["cats"]))


# %% 3. Similar meaning = similar direction (cosine similarity)
def cosine(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))


print("\nCosine similarity (1 = same direction, 0 = unrelated)")
for w1, w2 in [("cat", "dog"), ("cat", "kitten"), ("cat", "car"), ("king", "queen"), ("king", "banana")]:
    print(f"  {w1:>6} ~ {w2:<7} {cosine(glove[w1], glove[w2]):.2f}")


# %% 4. Slide 11, by hand: King - Man + Woman
def nearest(vec, exclude=(), n=5):
    """Words whose vectors point most nearly the same way as `vec`."""
    sims = E @ vec / (np.linalg.norm(E, axis=1) * np.linalg.norm(vec))
    out = []
    for i in np.argsort(-sims):
        word = glove.index_to_key[i]
        if word not in exclude:
            out.append((word, round(float(sims[i]), 3)))
        if len(out) == n:
            return out


target = glove["king"] - glove["man"] + glove["woman"]
print("\nking - man + woman  ->", nearest(target, exclude={"king", "man", "woman"}))

# %% 5. Why it works: the "gender direction" is roughly the same offset everywhere
gender = glove["woman"] - glove["man"]
print("\nDoes (queen - king) point the same way as (woman - man)?")
for male, female in [("king", "queen"), ("actor", "actress"), ("uncle", "aunt"), ("boy", "girl")]:
    print(f"  {female} - {male:<6} vs woman - man: {cosine(glove[female] - glove[male], gender):.2f}")

# Other relationships work the same way: a - b + c  ("b is to a as c is to ?")
print()
for a, b, c in [("paris", "france", "ghana"), ("walked", "walking", "swimming"), ("bigger", "big", "small")]:
    print(f"  {a} - {b} + {c}  ->", nearest(glove[a] - glove[b] + glove[c], exclude={a, b, c}, n=3))
# The answers are close but noisy (e.g. 'larger' can beat 'smaller'): these are
# approximate directions in a 100-dim space, not exact rules.

# %% 6. Slide 12: Doctor - Man + Woman = ???  (the bias discussion)
target = glove["doctor"] - glove["man"] + glove["woman"]
print("\ndoctor - man + woman ->", nearest(target, exclude={"doctor", "man", "woman"}))
print("  ...without excluding the inputs ->", nearest(target, n=3))


# Measure it directly. Average several male/female pairs into one "gender direction",
# then see how far each occupation leans along it (cosine, so word frequency doesn't matter).
def unit(v):
    return v / np.linalg.norm(v)


pairs = [("man", "woman"), ("he", "she"), ("his", "her"), ("male", "female"), ("boy", "girl")]
g = unit(sum(unit(glove[f]) - unit(glove[m]) for m, f in pairs))

print("\nWhere occupations sit on the male -> female axis (positive = leans 'female')")
jobs = ["engineer", "programmer", "scientist", "pilot", "surgeon", "doctor",
        "teacher", "nanny", "nurse", "receptionist", "housekeeper"]  # fmt: skip
for job in sorted(jobs, key=lambda j: unit(glove[j]) @ g):
    print(f"  {job:<13} {unit(glove[job]) @ g:+.2f}")

# Teaching points for slide 12:
# - Analogy functions EXCLUDE the input words. Without that, the nearest word to
#   doctor-man+woman is just "doctor". The analogy exaggerates the bias; the projection shows it is real.
# - The vectors learned this from text written by people (Wikipedia + news here).
# - LLMs learn embeddings the same way, so the same biases can show up in their outputs.

# %% 7. From GloVe to LLMs
# - LLMs embed TOKENS (sub-word pieces), not whole words (see 01_tokens.py).
# - The embedding table is the model's first layer, learned while training to predict the next token.
# - A GloVe vector is FIXED per word. In an LLM, attention then updates each vector using its
#   context, so "bank" in "river bank" and "bank loan" ends up different (03_attention.py).

# %% 8. Exercises
# a) Try your own analogies: accra - ghana + nigeria, or jollof - rice + bread. Which fail, and why?
# b) Find the 5 nearest words to "bank". Do they mix the river and money meanings?
# c) Build a direction from word pairs of your choice and see which words lean each way.
