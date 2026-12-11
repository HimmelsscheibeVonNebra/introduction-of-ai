# Bag of words and TF-IDF: a tiny search engine
# A document becomes a vector by counting its words. TF-IDF then turns the
# counts into weights, so that words found everywhere count for little and
# rare, telling words count for a lot. We use both to search three documents.

# %%
import numpy as np

docs = [
    "the robot cleans the floor",
    "the robot learns to walk",
    "the cat sleeps on the floor",
]
# Split every document into words, then list every distinct word once.
tokens = [d.split() for d in docs]
vocab = sorted({w for t in tokens for w in t})
print("vocabulary:", vocab)


# A small helper that prints a table: one row per document, one column per word.
def show(table, fmt):
    print(" " * 6 + "".join(f"{w:>7}" for w in vocab))
    for i, row in enumerate(table):
        print(f"doc {i} " + "".join(format(x, fmt).rjust(7) for x in row))


# %%
# Bag of words: count how often each word appears in each document.
# Word order is thrown away, as if the words were shaken in a bag.
counts = np.array([[t.count(w) for w in vocab] for t in tokens])
print("bag of words (counts):")
show(counts, "d")

# %%
# TF (term frequency): the share of this document taken by the word.
tf = counts / counts.sum(axis=1, keepdims=True)

# IDF (inverse document frequency): log(N / number of documents with the word).
# A word in every document gets log(3/3) = 0; a word in one document gets log(3).
N = len(docs)
df = (counts > 0).sum(axis=0)
idf = np.log(N / df)
for w, d_, i_ in zip(vocab, df, idf):
    print(f"{w:7} in {d_} of {N} documents -> idf = log({N}/{d_}) = {i_:.3f}")

tfidf = tf * idf
print("\nTF-IDF weights:")
show(tfidf, ".3f")


# %%
# Search: turn the query into the same kind of vector, then compare it with
# every document using cosine similarity (1 = same direction, 0 = nothing shared).
def cosine(u, v):
    if not u.any() or not v.any():
        return 0.0
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


def search(query):
    q_words = query.split()
    q_counts = np.array([q_words.count(w) for w in vocab])
    q_tfidf = q_counts / len(q_words) * idf
    print(f"\nquery: {query!r}")
    for i, d in enumerate(docs):
        print(f"  doc {i}  bag of words {cosine(q_counts, counts[i]):.3f}   "
              f"TF-IDF {cosine(q_tfidf, tfidf[i]):.3f}   {d!r}")


search("the robot")
search("robot floor")

# %%
# Try: add a fourth document "the robot sleeps", then search "the robot"
# again. Which numbers change, and why does adding a document change the
# IDF of words in the other documents?
