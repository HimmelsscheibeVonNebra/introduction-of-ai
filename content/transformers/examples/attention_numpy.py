# Self-attention in NumPy, one matrix at a time
# Every token makes a query ("what am I looking for?"), a key ("what do I
# contain?") and a value ("what will I pass on?"). Attention weights are a
# softmax over query-key dot products; each output is a weighted average of
# the values. A causal mask stops a token from looking at the future.

# %%
import numpy as np

rng = np.random.default_rng(0)
tokens = ["the", "robot", "picked", "up", "the", "red", "ball"]
T, d_model = len(tokens), 16
X = rng.normal(0, 1, (T, d_model))                  # stand-in for token embeddings


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def attention(Q, K, V, causal=False):
    d_k = Q.shape[-1]
    scores = Q @ K.swapaxes(-1, -2) / np.sqrt(d_k)  # (T, T): how much each token attends to each
    if causal:
        future = np.triu(np.ones(scores.shape[-2:], dtype=bool), k=1)
        scores = np.where(future, -np.inf, scores)
    weights = softmax(scores)
    return weights @ V, weights


# %%
# One head. All weights here are random and UNTRAINED, so the attention
# patterns below show the mechanics, not meaning; training shapes them.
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
# Why divide by sqrt(d_k)? Dot products of random d_k-dimensional vectors
# have variance d_k; without scaling, the softmax saturates into one-hot.
for d_k in [4, 64, 1024]:
    q, k = rng.normal(size=(1000, d_k)), rng.normal(size=(1000, d_k))
    raw = (q * k).sum(1)
    print(f"d_k={d_k:5}: std of q.k = {raw.std():6.1f}, after /sqrt(d_k) = {(raw / np.sqrt(d_k)).std():.2f}")

# %%
# Multi-head attention: h heads of size d_model/h run in parallel, each free
# to learn a different kind of relation; their outputs are concatenated and
# mixed by one more matrix.
h, d_head = 4, d_model // 4
Wq, Wk, Wv = (rng.normal(0, d_model ** -0.5, (d_model, d_model)) for _ in range(3))
Wo = rng.normal(0, d_model ** -0.5, (d_model, d_model))
split = lambda M: M.reshape(T, h, d_head).transpose(1, 0, 2)      # (h, T, d_head)
heads, weights = attention(split(X @ Wq), split(X @ Wk), split(X @ Wv), causal=True)
merged = heads.transpose(1, 0, 2).reshape(T, d_model) @ Wo
print("\nmulti-head: per-head outputs", heads.shape, "-> merged", merged.shape)
print("what 'ball' attends to, head by head:")
for i in range(h):
    top = np.argsort(-weights[i, -1])[:2]
    print(f"  head {i}: " + ", ".join(f"{tokens[j]}({weights[i, -1, j]:.2f})" for j in top))

# %%
# Attention has no idea of ORDER: permute the tokens and the outputs are
# permuted the same way. That is why transformers add positional information.
perm = rng.permutation(T)
out_perm, _ = attention(X[perm] @ Wq[:, :8], X[perm] @ Wk[:, :8], X[perm] @ Wv[:, :8])
out_orig, _ = attention(X @ Wq[:, :8], X @ Wk[:, :8], X @ Wv[:, :8])
print("\nwithout a mask or positions, attention is permutation-equivariant:", np.allclose(out_perm, out_orig[perm]))
