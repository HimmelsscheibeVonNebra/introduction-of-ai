# A naive Bayes spam filter from scratch
# Bayes' rule:  P(spam | words) is proportional to P(spam) * P(words | spam).
# The "naive" assumption: given the class, words appear independently, so
# P(words | spam) = product of P(word | spam). Laplace smoothing (+1) keeps a
# never-seen word from forcing a probability to zero.

# %%
import math
from collections import Counter

TRAIN = [
    ("spam", "win a free prize now"),
    ("spam", "free money claim your prize"),
    ("spam", "cheap pills free shipping now"),
    ("spam", "you won a free vacation claim now"),
    ("ham",  "meeting moved to monday morning"),
    ("ham",  "can you review my draft before the meeting"),
    ("ham",  "lunch on monday with the project team"),
    ("ham",  "the lecture notes are now online"),
    ("ham",  "please send the project report by friday"),
]


def train(data):
    class_counts = Counter(label for label, _ in data)
    word_counts = {label: Counter() for label in class_counts}
    for label, text in data:
        word_counts[label].update(text.split())
    vocab = {w for counts in word_counts.values() for w in counts}
    return class_counts, word_counts, vocab


def log_posteriors(text, model):
    class_counts, word_counts, vocab = model
    total = sum(class_counts.values())
    scores = {}
    for label in class_counts:
        n_words = sum(word_counts[label].values())
        score = math.log(class_counts[label] / total)              # log prior
        for w in text.split():
            p = (word_counts[label][w] + 1) / (n_words + len(vocab))  # Laplace smoothing
            score += math.log(p)                                   # sum of logs, not product
        scores[label] = score
    return scores


def classify(text, model):
    scores = log_posteriors(text, model)
    # turn log scores back into probabilities that sum to 1
    top = max(scores.values())
    exp = {k: math.exp(v - top) for k, v in scores.items()}
    z = sum(exp.values())
    return {k: v / z for k, v in exp.items()}


model = train(TRAIN)

# %%
for text in ["claim your free prize",
             "project meeting on friday",
             "free lunch with the team on monday",
             "the notes are free to download now"]:
    probs = classify(text, model)
    label = max(probs, key=probs.get)
    print(f"{probs['spam']:6.1%} spam  -> {label:4}  '{text}'")

# %%
# Which words push hardest towards spam? Compare P(word | spam) / P(word | ham).
class_counts, word_counts, vocab = model
n = {c: sum(word_counts[c].values()) for c in class_counts}
ratio = {w: ((word_counts["spam"][w] + 1) / (n["spam"] + len(vocab))) /
            ((word_counts["ham"][w] + 1) / (n["ham"] + len(vocab))) for w in vocab}
top = sorted(ratio, key=ratio.get, reverse=True)
print("most spam-like:", [(w, round(ratio[w], 1)) for w in top[:5]])
print("most ham-like: ", [(w, round(ratio[w], 2)) for w in top[-5:]])

# %%
# Why log probabilities? Multiplying hundreds of small numbers underflows to
# 0.0 in floating point; adding their logs does not. Try: remove the "+ 1"
# smoothing and classify "free lunch with the team on monday". What goes wrong?
