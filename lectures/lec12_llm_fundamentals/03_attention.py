"""Lecture 12, slide 15: self-attention on a 4-token toy sequence, with and without a causal mask.

Run:  uv run python lectures/lec12_llm_fundamentals/03_attention.py
Or cell by cell (# %%) in IPython / the VS Code Interactive Window.
"""

# %% 1. Setup: 4 tokens, each a 4-dim embedding
import numpy as np

np.set_printoptions(precision=2, suppress=True)
rng = np.random.default_rng(0)

tokens = ["The", "cat", "sat", "down"]
T, d_model, d_k = len(tokens), 4, 4  # sequence length, embedding size, Q/K size

X = rng.normal(size=(T, d_model))  # one row per token ("sequence" on the slide)
W_query = rng.normal(size=(d_model, d_k))
W_key = rng.normal(size=(d_model, d_k))
W_value = rng.normal(size=(d_model, d_k))


# %% 2. The slide-15 pseudocode, made runnable
def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)  # subtract the max for numerical stability
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def self_attention(sequence, mask=None):
    Q = sequence @ W_query  # what each token is looking for
    K = sequence @ W_key  # what each token can be matched on
    V = sequence @ W_value  # what each token passes on

    scores = Q @ K.T / np.sqrt(d_k)  # (T, T): row i = how much token i cares about each token j
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)  # blocked positions -> weight 0 after softmax

    attention_weights = softmax(scores)  # each row sums to 1
    context_vectors = attention_weights @ V  # weighted mix of value vectors
    return context_vectors, attention_weights


def show(weights, title):
    print(f"\n{title}  (rows = query token, columns = token attended to)")
    print("        " + "".join(f"{t:>7}" for t in tokens))
    for t, row in zip(tokens, weights, strict=True):
        print(f"{t:>7} " + "".join(f"{w:7.2f}" for w in row))


# %% 3. Without a mask: every token sees every other token, including future ones
out_full, w_full = self_attention(X)
show(w_full, "Full (bidirectional) attention - encoder style, e.g. BERT")
print("\n'The' puts weight on 'cat', 'sat', 'down', which come AFTER it.")

# %% 4. Causal mask: token i may only attend to tokens 0..i
causal_mask = np.tril(np.ones((T, T), dtype=bool))
print("\nCausal mask (True = allowed):")
print(causal_mask.astype(int))

out_causal, w_causal = self_attention(X, mask=causal_mask)
show(w_causal, "Causal attention - decoder style, e.g. GPT")
print("\nEverything above the diagonal is exactly 0: no token can see the future.")

# %% 5. The proof: change the LAST token and see who notices
X_changed = X.copy()
X_changed[3] = rng.normal(size=d_model)  # swap 'down' for a different word

out_full_2, _ = self_attention(X_changed)
out_causal_2, _ = self_attention(X_changed, mask=causal_mask)

print("\nHow much did each token's output change after editing only 'down'?")
print(f"{'token':>7} {'full':>10} {'causal':>10}")
for i, t in enumerate(tokens):
    d_full = np.abs(out_full_2[i] - out_full[i]).max()
    d_causal = np.abs(out_causal_2[i] - out_causal[i]).max()
    print(f"{t:>7} {d_full:10.4f} {d_causal:10.4f}")

print("""
Full attention: every token's output changes - earlier tokens 'read ahead'.
Causal attention: only 'down' changes. 'The', 'cat', 'sat' are computed from
the past alone, so their outputs are identical whatever comes next.""")

# %% 6. Check one row by hand: attention for "sat" (index 2)
Q, K, V = X @ W_query, X @ W_key, X @ W_value
i = 2
s = np.where(causal_mask[i], Q[i] @ K.T / np.sqrt(d_k), -np.inf)
w = softmax(s)
print("\n'sat' by hand:", w, "matches matrix version:", np.allclose(w @ V, out_causal[i]))

# %% 7. Why this matters for a decoder-only model
# A GPT-style model is trained to predict token i+1 from the output at position i.
# Without the mask, position 2 ('sat') could look at position 3 ('down') - the very
# token it is supposed to predict. Training would be cheating, and at generation time
# the future token doesn't exist yet. The mask makes training match generation.
#
# Bonus: because past positions never change, their K and V can be cached and reused
# when generating the next token. That is the "KV cache" that makes generation fast.

# %% 8. Exercises
# a) Set d_k = 64 and remove the / np.sqrt(d_k). Look at how "peaky" the softmax rows get.
# b) Add a second head with its own W_query/W_key/W_value, concatenate both outputs.
# c) Use the mask with -1e9 instead of -np.inf. Same result? Why might libraries prefer it?
