# Positions and one transformer block, step by step
# Attention alone cannot tell "dog bites man" from "man bites dog". We show
# it, fix it by adding position vectors, then push a sentence through one
# whole transformer block and watch the numbers and the shapes.

# %%
import numpy as np

# A random number generator with a fixed seed, so every run gives the same numbers.
rng = np.random.default_rng(1)
d = 8                                                            # numbers per token
# A dictionary: each word gets a vector of 8 random numbers, standing in for a
# learned embedding. The same word always has the same vector.
emb = {w: rng.normal(0, 1, d) for w in ["dog", "bites", "man"]}
# The matrices that turn a token into its query, key and value (random here).
Wq, Wk, Wv = (rng.normal(0, d ** -0.5, (d, d)) for _ in range(3))


# Softmax along the last axis: scores in, weights that add up to 1 out.
def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


# Plain self-attention (one head, no mask), as in the attention chapter.
def attention(X):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    weights = softmax(Q @ K.T / np.sqrt(d))
    return weights @ V


# %%
# Two sentences with the same words in a different order. We stack the word
# vectors into a table with one row per token, run attention, and compare what
# comes out for the word "dog" in each sentence.
s1 = ["dog", "bites", "man"]
s2 = ["man", "bites", "dog"]
out1 = attention(np.array([emb[w] for w in s1]))
out2 = attention(np.array([emb[w] for w in s2]))

# What does attention produce for "dog" in each sentence?
dog1 = out1[s1.index("dog")]
dog2 = out2[s2.index("dog")]
print("'dog' in 'dog bites man':", dog1[:4].round(3), "...")
print("'dog' in 'man bites dog':", dog2[:4].round(3), "...")
print("identical?", np.allclose(dog1, dog2))


# %%
# Sinusoidal position vectors, from the original transformer paper: every
# position gets its own pattern of sine and cosine waves of different speeds,
# like the hands of a clock that turn at different speeds, so no two positions
# look alike. Row = position, column = one of the 8 numbers.
def positions(T, d):
    P = np.zeros((T, d))
    for pos in range(T):
        for i in range(0, d, 2):
            angle = pos / 10000 ** (i / d)
            P[pos, i] = np.sin(angle)
            P[pos, i + 1] = np.cos(angle)
    return P


P = positions(3, d)
print("position vectors (row = position 0, 1, 2):")
print(P.round(2))

# Add the position vector to each word vector, then run attention again.
out1 = attention(np.array([emb[w] for w in s1]) + P)
out2 = attention(np.array([emb[w] for w in s2]) + P)
dog1, dog2 = out1[s1.index("dog")], out2[s2.index("dog")]
print("\nwith positions added:")
print("'dog' in 'dog bites man':", dog1[:4].round(3), "...")
print("'dog' in 'man bites dog':", dog2[:4].round(3), "...")
print("identical?", np.allclose(dog1, dog2))


# %%
# One transformer block for "dog bites man". Part 1: layer normalization
# rescales each token's numbers so that their mean is 0 and their spread is 1.
def layer_norm(x):
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    return (x - mean) / (std + 1e-5)


X = np.array([emb[w] for w in s1]) + P
h = layer_norm(X)
print("input X:", X.shape, "(3 tokens x 8 numbers)")
print(f"token 0 before layer norm: mean {X[0].mean():.2f}, std {X[0].std():.2f}")
print(f"token 0 after layer norm : mean {h[0].mean():.2f}, std {h[0].std():.2f}")

# %%
# Part 2: attention lets the tokens exchange information. The residual
# connection ADDS the result to the input instead of replacing it.
a = attention(h)
x = X + a
print("first 4 numbers of 'dog':")
print("  input     ", X[0, :4].round(2))
print("  attention ", a[0, :4].round(2))
print("  sum       ", x[0, :4].round(2))

# %%
# Part 3: an MLP works on each token separately: widen 8 -> 32 numbers,
# set negatives to 0 (ReLU), narrow 32 -> 8 again, and add (second residual).
W1 = rng.normal(0, d ** -0.5, (d, 4 * d))
W2 = rng.normal(0, (4 * d) ** -0.5, (4 * d, d))
hidden = np.maximum(layer_norm(x) @ W1, 0)
y = x + hidden @ W2
print("after attention + residual:", x.shape)
print("inside the MLP            :", hidden.shape)
print("block output              :", y.shape, "<- same shape as the input, so blocks can be stacked")
print("weights in this block     :", Wq.size + Wk.size + Wv.size + W1.size + W2.size)

# %%
# Part 4: the causal mask. A model that writes text left to right must not
# peek at later tokens. We compute the score table, replace every score above
# the diagonal by minus infinity, and softmax turns those into weights of 0.
scores = (h @ Wq) @ (h @ Wk).T / np.sqrt(d)
future = np.triu(np.ones((3, 3), dtype=bool), k=1)      # True above the diagonal
open_weights = softmax(scores)
causal_weights = softmax(np.where(future, -np.inf, scores))
print("weights without a mask (rows = dog, bites, man):")
print(open_weights.round(2))
print("weights with the causal mask:")
print(causal_weights.round(2))
print("'dog' is the first token, so with the mask it can only look at itself:", causal_weights[0].round(2))

# %%
# Try: build a fourth sentence "bites dog man" and check that, with
# positions, "dog" gets yet another vector. Then make the position vectors
# 10 times smaller (P / 10): do the two "dog" vectors become closer?
