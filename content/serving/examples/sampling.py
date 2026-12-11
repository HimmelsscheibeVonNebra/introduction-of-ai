# Picking the next token: greedy, temperature, top-k and top-p
# A language model gives every possible next word a probability. The DECODING rule then
# decides which word is actually written. We first try the idea by hand on three words,
# then build a tiny word model and compare the rules on whole texts.

# %%
import numpy as np

# By hand first. A model scores three candidate words after "the". These raw scores are
# called logits. A higher score means "more likely", but scores are not yet probabilities.
words = ["robot", "lab", "map"]
logits = np.array([2.0, 1.0, 0.5])


# Softmax turns scores into probabilities: raise e to each score, then divide by the total
# so the results add up to 1. The temperature T divides the scores first.
def softmax_with_temperature(scores, T):
    z = np.exp(scores / T)
    return z / z.sum()


# Low temperature sharpens the choice, high temperature flattens it.
for T in [0.5, 1.0, 2.0]:
    probs = softmax_with_temperature(logits, T)
    print(f"T = {T}: " + ", ".join(f"{w} {p:.2f}" for w, p in zip(words, probs)))

# %%
# Now a tiny language model. It only looks at the previous word and counts, in a few
# sentences, which word followed it (a "bigram" model).
from collections import Counter, defaultdict

text = (
    "the robot reads the map and plans a route . the robot follows the route to the lab . "
    "the lab is quiet and the robot waits for a student . a student asks the robot a question . "
    "the robot answers the question and the student smiles . the student writes a report . "
    "the report explains the route and the map . the map shows the lab and the library . "
    "a robot in the library reads a book about maps . the book explains how robots plan ."
).split()
vocab = sorted(set(text))
counts = defaultdict(Counter)
for a, b in zip(text, text[1:]):
    counts[a][b] += 1

# Example: which words followed "the", and how often?
print("words seen after 'the':", dict(counts["the"]))


# Turn the counts into log-probabilities of every vocabulary word. Adding 0.02 to every
# count gives unseen words a tiny chance instead of zero (this is called smoothing).
def next_logits(word):
    c = np.array([counts[word][w] for w in vocab], dtype=float) + 0.02
    return np.log(c / c.sum())


# %%
# One function for all decoding rules. It receives the scores and returns the index of the
# chosen word.
def decode(logits, rule, rng, T=1.0, k=5, p=0.9):
    # Greedy: always take the single highest score. No randomness at all.
    if rule == "greedy":
        return int(np.argmax(logits))
    # Every other rule: temperature first, then softmax (subtracting the maximum first
    # keeps the numbers from getting too big and does not change the result).
    z = logits / T
    probs = np.exp(z - z.max())
    probs /= probs.sum()
    # Top-k: keep only the k most likely words, set the rest to zero.
    if rule == "top-k":
        keep = np.argsort(probs)[-k:]
        mask = np.zeros_like(probs)
        mask[keep] = 1
        probs = probs * mask
    # Top-p: sort from most to least likely and keep words until their total reaches p.
    elif rule == "top-p":
        order = np.argsort(probs)[::-1]
        cum = np.cumsum(probs[order])
        cutoff = order[: np.searchsorted(cum, p) + 1]
        mask = np.zeros_like(probs)
        mask[cutoff] = 1
        probs = probs * mask
    # Renormalise so the kept probabilities add up to 1 again, then roll the dice.
    probs /= probs.sum()
    return int(rng.choice(len(probs), p=probs))


# One step, looked at closely: which words may follow "the", and what does temperature do
# to the chance of the top word?
l = next_logits("the")
pr = np.exp(l)
top = np.argsort(pr)[::-1][:6]
print("P(next | 'the'):", ", ".join(f"{vocab[i]} {pr[i]:.2f}" for i in top))
for T in [0.5, 1.0, 2.0]:
    z = np.exp(l / T)
    z /= z.sum()
    # Entropy measures how spread out the probabilities are: higher means more uncertain.
    print(f"  temperature {T}: top word {z.max():.2f}, entropy {-(z * np.log(z)).sum():.2f} nats")

# %%
# Generate a text: start at "the", then repeatedly pick the next word with the chosen rule.
def generate(rule, seed, n=25, **kw):
    rng = np.random.default_rng(seed)
    w, out = "the", ["the"]
    for _ in range(n):
        w = vocab[decode(next_logits(w), rule, rng, **kw)]
        out.append(w)
    return out


# Variety score: the share of word pairs in a text that are different from each other.
# 1.0 means no pair repeats; a low value means the text keeps repeating itself.
def distinct2(words):
    bigrams = list(zip(words, words[1:]))
    return len(set(bigrams)) / len(bigrams)


# Try five settings. Each makes 20 texts (seeds 0 to 19) so the numbers are not luck.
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
# Greedy decoding always picks the single most likely word, so it falls into a loop and
# every run is identical. Low temperature is safe but repetitive; high temperature is
# varied but drifts into nonsense, because the many unlikely words together get real
# probability. Top-k and top-p (nucleus) sampling cut off that long tail and keep the
# variety. Chat systems usually expose temperature and top-p; set temperature to 0 for
# repeatable output.
# Try: top-p with p = 0.5 and p = 0.99. Where is the sweet spot?
