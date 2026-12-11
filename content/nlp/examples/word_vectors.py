# Word vectors two ways: counting (PPMI + SVD) and predicting (word2vec)
# "You shall know a word by the company it keeps" (J. R. Firth, 1957).
# Both methods turn the neighbours a word appears with into a short list of
# numbers, so that words used in similar ways get similar vectors.

# %%
import numpy as np

# Build a made-up corpus from sentence templates. There are three kinds of
# words (animals, foods, cities), but nobody will tell the methods that.
rng = np.random.default_rng(0)
animals = ["cat", "dog", "horse", "rabbit", "tiger"]
foods = ["rice", "bread", "noodles", "apple", "soup"]
cities = ["seoul", "busan", "paris", "tokyo", "london"]
templates = [
    "the {a} chased the {b}", "a {a} sleeps near the {b}", "my {a} is hungry",
    "i ate {f} for lunch", "the {f} tastes good", "we cooked {f} at home",
    "she flew to {c} today", "{c} is a large city", "i live in {c} now",
]
# Each sentence becomes a list of words: pick a random template, fill its
# {slots} with random words, and split the text at the spaces.
sentences = []
for _ in range(3000):
    t = templates[rng.integers(len(templates))]
    sentences.append(t.format(a=rng.choice(animals), b=rng.choice(animals),
                              f=rng.choice(foods), c=rng.choice(cities)).split())
# A little extra structure: some animals have favourite foods.
favourites = [("rabbit", "apple"), ("horse", "apple"), ("dog", "bread"), ("cat", "soup")]
for _ in range(600):
    a, f = favourites[rng.integers(len(favourites))]
    sentences.append(f"the {a} ate the {f}".split())
# The vocabulary is every distinct word; idx maps a word to its row number.
vocab = sorted({w for s in sentences for w in s})
idx = {w: i for i, w in enumerate(vocab)}
V = len(vocab)
print(f"{len(sentences)} sentences, {V} distinct words, e.g. {' '.join(sentences[0])!r}")

# %%
# Method 1, step 1: a co-occurrence table. C[i, j] counts how often word j
# appears within 2 words of word i.
C = np.zeros((V, V))
for s in sentences:
    for i, w in enumerate(s):
        for j in range(max(0, i - 2), min(len(s), i + 3)):
            if j != i:
                C[idx[w], idx[s[j]]] += 1

# Step 2: PPMI. Raw counts are ruled by common words such as "the".
# PMI asks: do these two words meet MORE often than chance would predict?
total = C.sum()
pmi = np.log((C * total) / (C.sum(1, keepdims=True) * C.sum(0, keepdims=True)) + 1e-12)
ppmi = np.maximum(pmi, 0)                         # keep only the positive part
row = idx["rabbit"]
print("rabbit's top neighbours by raw count:", [vocab[j] for j in np.argsort(-C[row])[:4]])
print("rabbit's top neighbours by PPMI     :", [vocab[j] for j in np.argsort(-ppmi[row])[:4]])

# Step 3: SVD squeezes each 42-number row into 10 numbers that keep the most information.
U, S, _ = np.linalg.svd(ppmi)
vec_count = U[:, :10] * S[:10]
print("word vectors:", vec_count.shape)


# Nearest neighbours by cosine similarity.
def neighbours(vecs, word, k=4):
    v = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    sims = v @ v[idx[word]]
    order = [i for i in np.argsort(-sims) if vocab[i] != word][:k]
    return [(vocab[i], round(float(sims[i]), 2)) for i in order]


print("\nPPMI + SVD neighbours:")
for w in ["rabbit", "apple", "rice", "seoul"]:
    print(f"  {w:6} -> {neighbours(vec_count, w)}")

# %%
# Method 2: skip-gram with negative sampling (word2vec). For every (word,
# context) pair that really occurs, pull the two vectors together; for 5
# random "negative" words, push them apart.
D, lr, k_neg = 10, 0.05, 5
W_in = rng.normal(0, 0.1, (V, D))                 # the embedding layer: one row per word
W_out = np.zeros((V, D))                          # vectors for words used as context
pairs = [(idx[w], idx[s[j]]) for s in sentences for i, w in enumerate(s)
         for j in range(max(0, i - 2), min(len(s), i + 3)) if j != i]
counts = np.bincount([c for _, c in pairs], minlength=V) ** 0.75
neg_p = counts / counts.sum()                     # negatives drawn ~ frequency^0.75
print(f"{len(pairs)} (word, context) pairs")


# The sigmoid squeezes any number into the range 0 to 1, like a probability.
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# One epoch = one pass over every (word, context) pair, in random order.
for epoch in range(3):
    loss = 0.0
    for n in rng.permutation(len(pairs)):
        w, c = pairs[n]
        # Draw 5 random "negative" words for this pair.
        negs = rng.choice(V, size=k_neg, p=neg_p)
        targets = np.concatenate([[c], negs])
        labels = np.array([1.0] + [0.0] * k_neg)     # 1 = really together, 0 = random
        scores = sigmoid(W_out[targets] @ W_in[w])   # predicted chance of "together"
        g = scores - labels                          # how wrong each guess was
        loss -= np.log(scores[0] + 1e-9) + np.sum(np.log(1 - scores[1:] + 1e-9))
        # Nudge the vectors so that next time the guesses are less wrong.
        grad_in = g @ W_out[targets]
        W_out[targets] -= lr * np.outer(g, W_in[w])
        W_in[w] -= lr * grad_in
    print(f"epoch {epoch + 1}: average loss per pair {loss / len(pairs):.3f}")

print("\nword2vec neighbours:")
for w in ["rabbit", "apple", "rice", "seoul"]:
    print(f"  {w:6} -> {neighbours(W_in, w)}")

# %%
# Neither method was told which words are animals, foods or cities; words
# that fill the same slots in sentences end up close together.
# Try: change the window from 2 to 1 or 4 (the "- 2" and "+ 3" above), or
# give the cities a favourite food too. How do the neighbours change?
