# Byte-pair encoding (BPE) from scratch
# Language models never see letters or words -- they see integer token IDs.
# BPE builds the vocabulary from data: start from single characters, then
# repeatedly merge the most frequent adjacent pair into a new token. Frequent
# words become one token; rare words split into reusable pieces.

# %%
from collections import Counter

corpus = """
low lower lowest slow slower slowly
new newer newest renew renewal
learn learner learning relearn unlearn
agent agents agentic agency
token tokens tokenizer tokenization
""".split()
# Each word is a sequence of symbols, ending with "_" to mark the word end.
words = Counter(tuple(w) + ("_",) for w in corpus)


def pair_counts(words):
    pairs = Counter()
    for symbols, freq in words.items():
        for a, b in zip(symbols, symbols[1:]):
            pairs[(a, b)] += freq
    return pairs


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

vocab = sorted({s for symbols in words for s in symbols}, key=len, reverse=True)
print(f"\n{len(merges)} merges learned; longest tokens: {vocab[:8]}")

# %%
def tokenize(word):
    symbols = list(word) + ["_"]
    for a, b in merges:                       # apply merges in the order they were learned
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
# Real tokenizers work on BYTES, not characters, so any text -- including
# Korean, emoji or code -- can be encoded. A Korean syllable is 3 bytes in UTF-8:
for text in ["AI", "인공지능", "🤖"]:
    b = text.encode("utf-8")
    print(f"{text!r}: {len(text)} characters, {len(b)} bytes: {list(b)}")

# %%
# Unseen words ("relearning", "robot") still get tokens, built from smaller
# pieces. The cost: a model may need several tokens for words that were rare
# in ITS training data -- often non-English text -- which makes those
# languages slower and more expensive to process. And because the model sees
# "learn" + "ing", not l-e-a-r-n-i-n-g, it is surprisingly bad at questions
# like "how many r's are in strawberry".
