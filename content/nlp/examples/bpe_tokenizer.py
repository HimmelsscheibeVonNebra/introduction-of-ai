# Byte-pair encoding (BPE) from scratch
# Language models never see letters or words: they see whole numbers called
# token IDs. We look at three ways to cut text into pieces, then build a BPE
# tokenizer, the method behind almost every modern language model.

# %%
# Step 1: inside a computer, text is already numbers. UTF-8 stores every
# character as 1 to 4 bytes (numbers from 0 to 255).
for text in ["AI", "인공지능", "🤖"]:
    b = text.encode("utf-8")
    print(f"{text!r}: {len(text)} characters, {len(b)} bytes: {list(b)}")

# %%
# Step 2: two simple ways to cut a sentence into tokens.
sentence = "the learner is learning to relearn"
print("words     :", sentence.split())
print("characters:", list(sentence.replace(" ", "_")))

# %%
# Step 3: BPE learns its pieces from a small collection of words (a corpus).
from collections import Counter

corpus = (
    "low lower lowest slow slower slowly "
    "new newer newest renew renewal "
    "learn learner learning relearn unlearn "
    "agent agents agentic agency "
    "token tokens tokenizer tokenization"
).split()

# Each word starts as a sequence of single characters, plus "_" to mark where
# the word ends. A tuple is a list that cannot change, and Counter is a
# dictionary that remembers how many times each word appears.
words = Counter(tuple(w) + ("_",) for w in corpus)
print(len(corpus), "words, for example", list(words)[0])


# Count every pair of neighbouring symbols across all words.
# zip(symbols, symbols[1:]) pairs each symbol with the one after it.
def pair_counts(words):
    pairs = Counter()
    for symbols, freq in words.items():
        for a, b in zip(symbols, symbols[1:]):
            pairs[(a, b)] += freq
    return pairs


# Glue one chosen pair together everywhere it appears: walk along each word,
# and whenever the pair shows up, write the glued symbol instead of the two.
def merge(words, pair):
    new = Counter()
    for symbols, freq in words.items():
        out, i = [], 0
        while i < len(symbols):
            if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
                out.append(symbols[i] + symbols[i + 1])
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        new[tuple(out)] += freq
    return new


# %%
# Step 4: repeat "find the most frequent pair, merge it" up to 30 times.
# We stop early when no pair appears at least twice.
merges = []
for step in range(30):
    pairs = pair_counts(words)
    best, count = pairs.most_common(1)[0]
    if count < 2:
        break
    words = merge(words, best)
    merges.append(best)
    if step < 10 or step % 5 == 0:
        print(f"merge {step + 1:2}: {best[0]!r} + {best[1]!r} -> {best[0] + best[1]!r}  (seen {count} times)")

vocab = sorted({s for symbols in words for s in symbols}, key=lambda s: (-len(s), s))
print(f"\n{len(merges)} merges learned; longest tokens: {vocab[:8]}")


# %%
# Step 5: tokenize new words by replaying the merges in the order they were learned.
def tokenize(word):
    symbols = list(word) + ["_"]
    for a, b in merges:
        i = 0
        while i < len(symbols) - 1:
            if symbols[i] == a and symbols[i + 1] == b:
                symbols[i:i + 2] = [a + b]
            else:
                i += 1
    return symbols


for w in ["learning", "relearning", "newest", "slowest", "tokenizers", "agentless", "robot"]:
    print(f"{w:12} -> {tokenize(w)}")

# %%
# Try: add ten Korean words (학습, 학습자, 학습하다, 재학습 ...) to the corpus.
# Which pieces does BPE learn? Then raise range(30) to range(60): what happens
# to "learning"? Real tokenizers run the same idea on bytes instead of
# characters, with tens of thousands of merges.
