# Word vectors two ways: counting (PPMI + SVD) and predicting (word2vec)
# "You shall know a word by the company it keeps" (J. R. Firth, 1957).
# Both methods turn the contexts a word appears in into a short dense vector,
# so that words used in similar ways get similar vectors. The corpus is a
# generated one with three kinds of words: animals, foods and cities.

# %%
import numpy as np

rng = np.random.default_rng(0)
animals = ["cat", "dog", "horse", "rabbit", "tiger"]
foods = ["rice", "bread", "noodles", "apple", "soup"]
cities = ["seoul", "busan", "paris", "tokyo", "london"]
templates = [
    "the {a} chased the {b}", "a {a} sleeps near the {b}", "my {a} is hungry",
    "i ate {f} for lunch", "the {f} tastes good", "we cooked {f} at home",
    "she flew to {c} today", "{c} is a large city", "i live in {c} now",
]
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
vocab = sorted({w for s in sentences for w in s})
idx = {w: i for i, w in enumerate(vocab)}
V = len(vocab)
print(f"{len(sentences)} sentences, {V} distinct words")

# %%
# Method 1: count co-occurrences in a window of 2, re-weight with positive
# pointwise mutual information, compress with SVD (Deep Learning from Scratch 2, ch. 2).
C = np.zeros((V, V))
for s in sentences:
    for i, w in enumerate(s):
        for j in range(max(0, i - 2), min(len(s), i + 3)):
            if j != i:
                C[idx[w], idx[s[j]]] += 1
total = C.sum()
pmi = np.log((C * total) / (C.sum(1, keepdims=True) * C.sum(0, keepdims=True)) + 1e-12)
ppmi = np.maximum(pmi, 0)
U, S, _ = np.linalg.svd(ppmi)
vec_count = U[:, :10] * S[:10]                    # 10-dimensional word vectors


def neighbours(vecs, word, k=4):
    v = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    sims = v @ v[idx[word]]
    order = [i for i in np.argsort(-sims) if vocab[i] != word][:k]
    return [(vocab[i], round(float(sims[i]), 2)) for i in order]


print("\nPPMI + SVD neighbours:")
for w in ["rabbit", "apple", "rice", "seoul"]:
    print(f"  {w:6} -> {neighbours(vec_count, w)}")

# %%
# Method 2: skip-gram with negative sampling (word2vec). For each (word,
# context) pair that really occurs, push their vectors together; for a few
# random "negative" words, push them apart. Plain SGD on a logistic loss.
D, lr, k_neg = 10, 0.05, 5
W_in = rng.normal(0, 0.1, (V, D))
W_out = np.zeros((V, D))
pairs = [(idx[w], idx[s[j]]) for s in sentences for i, w in enumerate(s)
         for j in range(max(0, i - 2), min(len(s), i + 3)) if j != i]
counts = np.bincount([c for _, c in pairs], minlength=V) ** 0.75
neg_p = counts / counts.sum()                     # negatives drawn ~ frequency^0.75


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


for epoch in range(3):
    loss = 0.0
    for n in rng.permutation(len(pairs)):
        w, c = pairs[n]
        negs = rng.choice(V, size=k_neg, p=neg_p)
        targets = np.concatenate([[c], negs])
        labels = np.array([1.0] + [0.0] * k_neg)
        scores = sigmoid(W_out[targets] @ W_in[w])
        g = scores - labels                       # gradient of the logistic loss
        loss -= np.log(scores[0] + 1e-9) + np.sum(np.log(1 - scores[1:] + 1e-9))
        grad_in = g @ W_out[targets]
        W_out[targets] -= lr * np.outer(g, W_in[w])
        W_in[w] -= lr * grad_in
    print(f"epoch {epoch + 1}: average loss per pair {loss / len(pairs):.3f}")

print("\nword2vec neighbours:")
for w in ["rabbit", "apple", "rice", "seoul"]:
    print(f"  {w:6} -> {neighbours(W_in, w)}")

# %%
# Neither method was told which words are animals, foods or cities. Words
# that fill the same slots in sentences end up close together. word2vec also
# picks up finer structure: "apple" is closer to "bread" and "soup" -- the
# other foods the animals eat -- than to "rice" and "noodles". Real word2vec
# is trained on billions of words with 100-300 dimensions; the embedding
# layer at the bottom of every language model (Chapter 28) plays the same role.
