# A naive Bayes spam filter from scratch
# We learn from nine labelled messages just by counting words, then use Bayes'
# rule to score new messages. "Naive" means we pretend that, once we know the
# class of a message, its words appear independently of each other.

# %%
import math
from collections import Counter

# Training data: (label, message). "ham" means a normal, wanted message.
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

# %%
# Step 1: count. How many messages of each class, and how often each word
# appears in each class. That is all the "training" there is.
class_counts = Counter(label for label, text in TRAIN)
word_counts = {"spam": Counter(), "ham": Counter()}
for label, text in TRAIN:
    word_counts[label].update(text.split())
vocab = sorted(set(word_counts["spam"]) | set(word_counts["ham"]))

print("messages per class:", dict(class_counts))
print("words in spam:", sum(word_counts["spam"].values()), "| words in ham:", sum(word_counts["ham"].values()))
print("different words (the vocabulary):", len(vocab))
print("'free' appears", word_counts["spam"]["free"], "times in spam and", word_counts["ham"]["free"], "times in ham")

# %%
# Step 2: turn counts into probabilities. Laplace smoothing adds 1 to every
# count, so a word never seen in one class gets a small chance instead of 0.
def p_word(word, label):
    n_words = sum(word_counts[label].values())
    return (word_counts[label][word] + 1) / (n_words + len(vocab))


for w in ["free", "meeting", "pizza"]:
    print(f"P({w} | spam) = {p_word(w, 'spam'):.4f}   P({w} | ham) = {p_word(w, 'ham'):.4f}")

# %%
# Step 3: score one message by hand. Start from the prior P(class), then
# multiply by P(word | class) for every word in the message.
prior = {label: class_counts[label] / len(TRAIN) for label in class_counts}
message = "claim your free prize"
score = dict(prior)
print(f"start with the priors:  spam {score['spam']:.3f}   ham {score['ham']:.3f}")
for w in message.split():
    for label in score:
        score[label] = score[label] * p_word(w, label)
    print(f"after '{w}':".ljust(22), f"spam {score['spam']:.2e}   ham {score['ham']:.2e}")
total = score["spam"] + score["ham"]
print(f"P(spam | message) = {score['spam']:.2e} / {total:.2e} = {score['spam'] / total:.3f}")

# %%
# Step 4: why logarithms? Multiplying many small numbers ends in 0.0 (the
# computer runs out of digits), while adding their logarithms does not.
product = 1.0
log_sum = 0.0
for _ in range(400):
    product = product * 0.01
    log_sum = log_sum + math.log(0.01)
print("0.01 multiplied 400 times:", product)
print("the sum of 400 logarithms:", round(log_sum, 1))

# %%
# Step 5: the whole classifier, adding logarithms instead of multiplying.
def classify(text):
    log_score = {}
    for label in class_counts:
        log_score[label] = math.log(prior[label])
        for w in text.split():
            log_score[label] = log_score[label] + math.log(p_word(w, label))
    # Turn the log scores back into probabilities that add up to 1.
    top = max(log_score.values())
    back = {label: math.exp(s - top) for label, s in log_score.items()}
    total = sum(back.values())
    return {label: v / total for label, v in back.items()}


for text in ["claim your free prize",
             "project meeting on friday",
             "free lunch with the team on monday",
             "the notes are free to download now"]:
    probs = classify(text)
    label = "spam" if probs["spam"] > 0.5 else "ham"
    print(f"{probs['spam']:6.1%} spam  -> {label:4}  '{text}'")

# %%
# Which words push hardest? Compare P(word | spam) with P(word | ham).
ratio = {w: p_word(w, "spam") / p_word(w, "ham") for w in vocab}
ranked = sorted(vocab, key=lambda w: ratio[w], reverse=True)
print("most spam-like:", [(w, round(ratio[w], 1)) for w in ranked[:5]])
print("most ham-like: ", [(w, round(ratio[w], 2)) for w in ranked[-5:]])

# %%
# Try: switch smoothing off by changing the last line of p_word to
#     return word_counts[label][word] / n_words
# and run the cells again. Which message breaks, and why?
