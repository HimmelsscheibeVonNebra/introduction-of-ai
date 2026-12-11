# Attention by hand: a soft dictionary lookup
# A dictionary finds a value by an exact key. Attention finds values by
# similarity instead: it compares a question (the query) with every key,
# turns the scores into weights that add up to 1, and blends the values.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np

# A normal Python dictionary: an exact key gives exactly one value.
prices = {"apple": 3.0, "bread": 5.0, "milk": 2.0}
print("price of bread:", prices["bread"])
print("is 'bun' a key?", "bun" in prices)

# %%
# A soft lookup. Describe every key with two numbers: [baked?, sweet?].
keys = np.array([[0.0, 1.0],     # apple: not baked, sweet
                 [1.0, 0.2],     # bread: baked, a little sweet
                 [0.0, 0.3]])    # milk: not baked, slightly sweet
values = np.array([3.0, 5.0, 2.0])
query = np.array([1.0, 0.6])     # "bun": baked and fairly sweet

# One dot product per key: how well does each key match the question?
scores = keys @ query
print("scores:", scores)

# %%
# Softmax turns scores into weights: exp() makes every score positive,
# then dividing by the total makes the weights add up to 1.
e = np.exp(scores)
weights = e / e.sum()
for name, s, ex, w in zip(prices, scores, e, weights):
    print(f"{name:6} score {s:.2f}   exp {ex:.3f}   weight {w:.3f}")
print("the weights add up to", round(float(weights.sum()), 3))

# The answer is a weighted average of the values: mostly bread, a bit of the rest.
answer = weights @ values
print(f"soft price of a bun = {answer:.2f}")

# %%
# Self-attention: every word of a sentence asks a question about the others.
words = ["Mina", "fed", "the", "cat", "because", "it", "was", "hungry"]
# Hand-made features: [person, animal, action, pronoun, describing, small word]
X = np.array([
    [1, 0, 0, 0, 0, 0],   # Mina
    [0, 0, 1, 0, 0, 0],   # fed
    [0, 0, 0, 0, 0, 1],   # the
    [0, 1, 0, 0, 0, 0],   # cat
    [0, 0, 0, 0, 0, 1],   # because
    [0, 0, 0, 1, 0, 0],   # it
    [0, 0, 1, 0, 0, 0],   # was
    [0, 0, 0, 0, 1, 0],   # hungry
], dtype=float)

# What does each kind of word look for? Row = kind of asking word,
# column = feature it looks for. Real models LEARN this matrix; we write it.
W_q = 4 * np.array([
    [0, 0, 1, 0, 0, 0],   # a person looks for an action (what did I do?)
    [0, 0, 0, 0, 1, 0],   # an animal looks for a describing word
    [1, 0, 0, 0, 0, 0],   # an action looks for a person (who did it?)
    [0, 1, 0, 0, 0, 0],   # a pronoun looks for an animal (who is "it"?)
    [0, 0, 0, 1, 0, 0],   # a describing word looks for a pronoun
    [0, 0, 0, 0, 0, 0],   # a small word looks for nothing in particular
])
Q = X @ W_q   # queries: every word's question
K = X         # keys: what every word offers to be found by
V = X         # values: what every word passes on

# %%
# The same three steps for all words at once: scores, softmax, weighted average.
scores = Q @ K.T
weights = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)
output = weights @ V

print(" " * 9 + "".join(f"{w:>8}" for w in words))
for w, row in zip(words, weights):
    print(f"{w:>8} " + "".join(f"{x:8.2f}" for x in row))

i = words.index("it")
print("\n'it' before attention:", X[i])
print("'it' after attention :", output[i].round(2), "<- now mostly 'animal'")

# %%
# A heat map of the weights: each row is one word asking, brighter = more attention.
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(weights, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(words)), words, rotation=45)
ax.set_yticks(range(len(words)), words)
ax.set_xlabel("attended to (keys)")
ax.set_ylabel("asking word (queries)")
for r in range(len(words)):
    for c in range(len(words)):
        ax.text(c, r, f"{weights[r, c]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if weights[r, c] > 0.5 else "black")
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("Attention weights in 'Mina fed the cat because it was hungry'")
fig.tight_layout()
fig.savefig("attention_by_hand.png", dpi=110)  # script-only

# %%
# Try: change the strength 4 in W_q to 1, then to 10. What happens to the
# weights of "it"? Then let pronouns look for people too (put a 1 in the
# first column of the pronoun row): who does "it" attend to now?
