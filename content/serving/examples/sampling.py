# Picking the next token: greedy, temperature, top-k and top-p
# A language model outputs a probability for every possible next token; the
# DECODING rule decides which one is actually written. To see the effect on
# whole texts, we use a small word-level bigram model trained on a few
# sentences, then generate with each rule and measure repetition and variety.

# %%
from collections import Counter, defaultdict

import numpy as np

text = """
the robot reads the map and plans a route . the robot follows the route to the lab .
the lab is quiet and the robot waits for a student . a student asks the robot a question .
the robot answers the question and the student smiles . the student writes a report .
the report explains the route and the map . the map shows the lab and the library .
a robot in the library reads a book about maps . the book explains how robots plan .
""".split()
vocab = sorted(set(text))
idx = {w: i for i, w in enumerate(vocab)}
counts = defaultdict(Counter)
for a, b in zip(text, text[1:]):
    counts[a][b] += 1


def next_logits(word):
    """log-probabilities of the next word (add-0.02 smoothing over the vocabulary)."""
    c = np.array([counts[word][w] for w in vocab], dtype=float) + 0.02
    return np.log(c / c.sum())


# %%
def decode(logits, rule, rng, T=1.0, k=5, p=0.9):
    if rule == "greedy":
        return int(np.argmax(logits))
    z = logits / T
    probs = np.exp(z - z.max()); probs /= probs.sum()
    if rule == "top-k":
        keep = np.argsort(probs)[-k:]
        mask = np.zeros_like(probs); mask[keep] = 1
        probs = probs * mask
    elif rule == "top-p":
        order = np.argsort(probs)[::-1]
        cum = np.cumsum(probs[order])
        cutoff = order[: np.searchsorted(cum, p) + 1]     # smallest set with mass >= p
        mask = np.zeros_like(probs); mask[cutoff] = 1
        probs = probs * mask
    probs /= probs.sum()
    return int(rng.choice(len(probs), p=probs))


# One step, looked at closely: what may follow "the"?
l = next_logits("the")
pr = np.exp(l)
top = np.argsort(pr)[::-1][:6]
print("P(next | 'the'):", ", ".join(f"{vocab[i]} {pr[i]:.2f}" for i in top))
for T in [0.5, 1.0, 2.0]:
    z = np.exp(l / T); z /= z.sum()
    print(f"  temperature {T}: top word {z.max():.2f}, entropy {-(z * np.log(z)).sum():.2f} nats")

# %%
def generate(rule, seed, n=25, **kw):
    rng = np.random.default_rng(seed)
    w, out = "the", ["the"]
    for _ in range(n):
        w = vocab[decode(next_logits(w), rule, rng, **kw)]
        out.append(w)
    return out


def distinct2(words):
    bigrams = list(zip(words, words[1:]))
    return len(set(bigrams)) / len(bigrams)


settings = [("greedy", {}), ("sample T=0.7", {"T": 0.7}), ("sample T=1.5", {"T": 1.5}),
            ("top-k k=3", {"k": 3}), ("top-p p=0.9", {"p": 0.9})]
for name, kw in settings:
    rule = name.split()[0] if name.split()[0] in ("greedy", "top-k", "top-p") else "sample"
    samples = [generate(rule, s, **kw) for s in range(20)]
    d2 = np.mean([distinct2(s) for s in samples])
    unique = len({" ".join(s) for s in samples})
    print(f"\n{name:13} distinct bigrams {d2:.2f}, {unique:2}/20 different texts")
    print("   ", " ".join(samples[0]))

# %%
# Greedy decoding always picks the single most likely word, so it falls into
# a loop and every run is identical. Low temperature is safe but repetitive;
# high temperature is varied but drifts into nonsense, because the many
# unlikely words together get real probability. Top-k and top-p (nucleus)
# sampling cut off that long tail and keep the variety. Chat systems usually
# expose temperature and top-p; set temperature to 0 for repeatable output.
# Try: top-p with p = 0.5 and p = 0.99. Where is the sweet spot?
