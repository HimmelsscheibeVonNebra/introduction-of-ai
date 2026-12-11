# Putting it together: counting words
# A first taste of how a computer "reads" text: split it into words and count
# them with a dictionary. This uses everything from the chapter.

# %%
text = "the cat sat on the mat and the dog sat on the log"
words = text.split()
print(words)
print(len(words), "words")

# %%
# Count each word with a dictionary: word -> how many times we have seen it.
counts = {}
for w in words:
    if w in counts:
        counts[w] = counts[w] + 1
    else:
        counts[w] = 1
print(counts)

# %%
# Sort the (word, count) pairs by count, largest first, and draw a text bar chart.
pairs = list(counts.items())
print("first pairs:", pairs[:3])
pairs = sorted(pairs, key=lambda pair: pair[1], reverse=True)
for word, n in pairs[:4]:
    print(f"{word:4} {'#' * n} {n}")

# %%
# Wrap it in a function so it works for any text.
def count_words(text):
    counts = {}
    for w in text.lower().split():
        counts[w] = counts.get(w, 0) + 1
    return counts


print(count_words("To be or not to be"))

# %%
# Try: count the words of a sentence you like. What happens to "cat," and
# "cat" — are they the same word? (Hint: text.replace(",", "") removes commas.)
