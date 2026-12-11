# Self-attention in NumPy, one matrix at a time
# Every token makes a query ("what am I looking for?"), a key ("what do I
# contain?") and a value ("what will I pass on?"). The weights are a softmax
# over query-key dot products. All the numbers here are random and untrained,
# so we study the mechanics (shapes, scaling, heads), not meaning.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np

# A random number generator with a fixed seed: every run gives the same numbers.
rng = np.random.default_rng(0)
tokens = ["the", "robot", "picked", "up", "the", "red", "ball"]
T, d_model = len(tokens), 16                        # 7 tokens, 16 numbers each
# X is a table with one row per token: random numbers standing in for embeddings.
X = rng.normal(0, 1, (T, d_model))


# Softmax along one axis: turns each row of scores into weights that add up to 1.
# Subtracting the largest score first changes nothing mathematically, but it
# keeps exp() from producing numbers too big for the computer.
def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


# Scaled dot-product attention: scores = Q.K / sqrt(d_k), softmax, then a
# weighted average of the values. With causal=True a token may not look at
# later tokens (a "mask"; the transformers chapter explains it in detail).
def attention(Q, K, V, causal=False):
    d_k = Q.shape[-1]
    scores = Q @ K.swapaxes(-1, -2) / np.sqrt(d_k)  # (T, T): token i looking at token j
    if causal:
        future = np.triu(np.ones(scores.shape[-2:], dtype=bool), k=1)
        scores = np.where(future, -np.inf, scores)  # -inf becomes weight 0 after softmax
    weights = softmax(scores)
    return weights @ V, weights


# %%
# One head. Three random matrices turn each embedding into a query, a key
# and a value of 8 numbers. Untrained, so the patterns carry no meaning yet.
# (The generator expression makes three matrices; they are unpacked into three names.)
Wq, Wk, Wv = (rng.normal(0, d_model ** -0.5, (d_model, 8)) for _ in range(3))
Q, K, V = X @ Wq, X @ Wk, X @ Wv
print("shapes: X", X.shape, " Q/K/V", Q.shape)
out, w = attention(Q, K, V, causal=True)
print("output", out.shape)
print("\ncausal attention weights (row = token attending, columns = tokens attended to):")
print(" " * 8 + "".join(f"{t:>7}" for t in tokens))
for t, row in zip(tokens, w):
    print(f"{t:>8}" + "".join(f"{v:7.2f}" for v in row))
print("each row sums to 1:", np.allclose(w.sum(axis=1), 1), "; upper triangle is 0:", np.allclose(np.triu(w, 1), 0))

# %%
# Why divide by sqrt(d_k)? First, what softmax does with big scores: the same
# scores multiplied by 10 give almost all the weight to the largest one.
for scale in [1, 10]:
    print(f"softmax of {scale} x [1, 2, 3] =", softmax(scale * np.array([1.0, 2.0, 3.0])).round(3))

# Dot products of random d_k-dimensional vectors spread out more as d_k grows;
# without scaling, softmax would give one-hot weights.
for d_k in [4, 64, 1024]:
    q, k = rng.normal(size=(1000, d_k)), rng.normal(size=(1000, d_k))
    raw = (q * k).sum(1)
    print(f"d_k={d_k:5}: std of q.k = {raw.std():6.1f}, after /sqrt(d_k) = {(raw / np.sqrt(d_k)).std():.2f}")

# %%
# Multi-head attention: 4 heads of 4 numbers each run side by side, each free
# to learn a different kind of relation; their outputs are joined and mixed
# by one more matrix, Wo. "split" cuts each 16-number row into 4 pieces of 4
# numbers and moves the head number to the front (a lambda is a one-line function).
h, d_head = 4, d_model // 4
Wq, Wk, Wv = (rng.normal(0, d_model ** -0.5, (d_model, d_model)) for _ in range(3))
Wo = rng.normal(0, d_model ** -0.5, (d_model, d_model))
split = lambda M: M.reshape(T, h, d_head).transpose(1, 0, 2)      # (T, 16) -> (4 heads, T, 4)
heads, weights = attention(split(X @ Wq), split(X @ Wk), split(X @ Wv), causal=True)
merged = heads.transpose(1, 0, 2).reshape(T, d_model) @ Wo
print("\nmulti-head: per-head outputs", heads.shape, "-> merged", merged.shape)
print("what 'ball' attends to, head by head:")
for i in range(h):
    top = np.argsort(-weights[i, -1])[:2]
    print(f"  head {i}: " + ", ".join(f"{tokens[j]}({weights[i, -1, j]:.2f})" for j in top))

# %%
# Picture: the single head's causal weights. Each row is one token asking; the
# upper-right triangle is empty because no token may look at a later token.
fig, ax = plt.subplots(figsize=(5, 4.3))
ax.imshow(w, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(T), tokens, rotation=45)
ax.set_yticks(range(T), tokens)
ax.set_xlabel("attended to")
ax.set_ylabel("attending token")
ax.set_title("Causal attention weights (one head, untrained)")
fig.tight_layout()
fig.savefig("causal_weights.png", dpi=110)  # script-only

# %%
# Try: remove "/ np.sqrt(d_k)" from attention() and set the head size to 256
# instead of 8. Print the weights again: what happens to each row?
