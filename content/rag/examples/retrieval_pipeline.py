# A retrieval pipeline from scratch: keyword, dense, hybrid, rerank
# Retrieval-augmented generation (RAG) first FINDS passages, then lets a language model
# answer from them. Answers can only be as good as what was found, so this example builds
# and measures the finding part: chunk a small collection, search it with BM25 (keywords)
# and with dense LSA vectors (meaning), fuse the two rankings, rerank the top hits, and
# score every variant with recall@k and MRR on hand-written questions.

# %%
import math
import re
from collections import Counter

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

# A small "course handbook": original passages about topics from this course. It is a
# dictionary: each key (like "turing") is the name of a document, each value its text.
DOCS = {
    "turing": "Alan Turing proposed the imitation game in 1950. A judge chats with a hidden human and a hidden machine; if the judge cannot tell them apart, the machine passes. Today this is called the Turing test.",
    "dartmouth": "The Dartmouth workshop of 1956 gave the field its name. John McCarthy coined the term artificial intelligence when he and his colleagues proposed a summer study of thinking machines.",
    "winter": "Two AI winters followed periods of hype. Funding was cut in the 1970s when early promises were not met, and again in the late 1980s when expert systems proved brittle and costly to maintain.",
    "perceptron": "Rosenblatt's perceptron learns a straight decision boundary from examples. Minsky and Papert showed in 1969 that a single-layer perceptron cannot learn the XOR function.",
    "agent": "An intelligent agent perceives its environment through sensors and acts on it through actuators. A rational agent chooses the action expected to maximise its performance measure.",
    "bfs": "Breadth-first search expands the shallowest node first using a FIFO queue. It finds the solution with the fewest steps, which is optimal only when every step costs the same.",
    "astar": "A* search orders the frontier by g plus h, the cost so far plus a heuristic estimate of the remaining cost. With an admissible heuristic that never overestimates, A* returns an optimal path.",
    "minimax": "Minimax assumes both players play perfectly: MAX picks the highest value and MIN the lowest. Alpha-beta pruning skips branches that cannot change the decision and returns the same value.",
    "csp": "A constraint satisfaction problem has variables, domains and constraints. Backtracking with minimum remaining values and forward checking solves a Sudoku with far fewer assignments.",
    "bayes": "Bayes' rule turns the probability of evidence given a cause into the probability of the cause given the evidence. Ignoring the prior, the base rate, is a common reasoning error.",
    "overfit": "Overfitting happens when a model memorises noise in the training data. Training error keeps falling while error on held-out test data rises, so always measure on data the model has not seen.",
    "leakage": "Data leakage lets information from the test set reach training, for example when features are selected on the whole dataset before cross-validation. The model looks excellent and fails in use.",
    "forest": "A random forest averages many decision trees, each trained on a bootstrap sample with random feature subsets. Averaging trees whose errors are partly independent reduces variance.",
    "kmeans": "k-means clustering alternates between assigning points to the nearest centre and moving each centre to the mean of its points. It assumes round clusters of similar size.",
    "backprop": "Backpropagation applies the chain rule layer by layer, from the loss back to every weight. A numerical gradient check compares it with finite differences to catch bugs.",
    "adam": "Adam combines momentum with a per-parameter adaptive step size and bias correction. AdamW applies weight decay separately and is used to train most transformers.",
    "cnn": "A convolutional network slides small shared filters across an image, so it needs far fewer weights than a fully connected network and tolerates small shifts of the input.",
    "lstm": "In a plain recurrent network the gradient shrinks at every time step. The LSTM cell keeps an additive memory controlled by forget, input and output gates.",
    "bpe": "Byte-pair encoding builds a tokenizer vocabulary by repeatedly merging the most frequent adjacent pair of symbols. Rare words are split into reusable pieces.",
    "attention": "Self-attention compares a query with every key, turns the scores into weights with a softmax and averages the values. Scores are divided by the square root of the key dimension.",
    "transformer": "A transformer block applies masked self-attention and then a feed-forward network, each wrapped in a residual connection and layer normalisation. GPT stacks such blocks.",
    "kvcache": "During generation an LLM stores the keys and values of earlier tokens in a KV cache, so each new token only computes attention for itself instead of recomputing the whole prefix.",
    "rlhf": "Reinforcement learning from human feedback trains a reward model on human preference comparisons and then optimises the language model against that reward.",
    "embedding": "An embedding maps text to a vector so that similar meanings get nearby vectors. Cosine similarity between embeddings is the basis of dense retrieval.",
    "drift": "After deployment, data drift changes the input distribution and concept drift changes the link between inputs and labels. Monitor inputs, outputs and, when labels arrive, accuracy.",
}
# Questions with the passage that answers them (the "gold" label). Some share words with
# their passage; others are paraphrased, as real users write.
QUESTIONS = [
    ("Who named the field?", "dartmouth"),
    ("Which simple neuron model cannot compute exclusive or?", "perceptron"),
    ("Which pathfinding method stays optimal with an estimate that is never too high?", "astar"),
    ("My classifier scored brilliantly in cross-validation but flopped with real users. Why?", "leakage"),
    ("Why do vanilla RNNs struggle to remember things from many steps ago?", "lstm"),
    ("How is an unseen word turned into tokens?", "bpe"),
    ("A test is accurate but the disease is rare. What do people forget?", "bayes"),
    ("How can I verify my backward pass?", "backprop"),
    ("How do I know my deployed model is still working?", "drift"),
    ("What does a game-playing program assume about its opponent?", "minimax"),
    ("What optimiser trains most transformers?", "adam"),
    ("How do Sudoku solvers decide which cell to fill next?", "csp"),
]

# %%
# 1. Chunking. Real documents are long; we split them into overlapping windows of words so
# that each chunk is small enough to embed and to quote. First a tiny case by hand: 10 words,
# window of 5, overlap of 2. The window slides by 5 - 2 = 3 words each time.
def chunk(text, size=24, overlap=8):
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]


for piece in chunk("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10", size=5, overlap=2):
    print("  tiny chunk:", piece)

# Now chunk every document. chunk_doc remembers which document each chunk came from.
chunks, chunk_doc = [], []
for doc_id, text in DOCS.items():
    for c in chunk(text):
        chunks.append(c)
        chunk_doc.append(doc_id)
print(f"{len(DOCS)} documents -> {len(chunks)} chunks (24 words, 8 overlapping)")
print("example chunks of 'winter':")
for c, d in zip(chunks, chunk_doc):
    if d == "winter":
        print("  -", c)

# %%
# 2. Keyword search: BM25, the standard ranking function of search engines. A chunk scores
# higher for each query word it contains, and rare words count more. First clean the text:
# lowercase it, keep only letters and digits, and drop little "stop words" like "the".
STOP = set("a an the of and or to in is it its on for with by as at be are was were that this from when what which who how why do does can not".split())


def tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


# Prepare numbers BM25 needs: each chunk's words, the number of chunks N, the average chunk
# length, and df, the number of chunks that contain each word (document frequency).
chunk_tokens = [tokens(c) for c in chunks]
N = len(chunks)
avg_len = sum(len(t) for t in chunk_tokens) / N
df = Counter(w for t in chunk_tokens for w in set(t))


# The BM25 score of every chunk for a query. For each query word found in a chunk: idf (how
# rare the word is) times a term-frequency part that saturates, so a word repeated ten times
# does not count ten times, and is reduced for long chunks (b controls this).
def bm25_scores(query, k1=1.5, b=0.75):
    q = tokens(query)
    scores = np.zeros(N)
    for i, t in enumerate(chunk_tokens):
        tf = Counter(t)
        for w in q:
            if w in tf:
                idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
                scores[i] += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avg_len))
    return scores


# By hand for one word. A word in only 1 of the chunks is rarer than one in 10, so it gets
# a bigger idf. Here idf = ln(1 + (N - df + 0.5) / (df + 0.5)).
for word in ["xor", "attention", "model"]:
    d = df.get(word, 0)
    print(f"  '{word}' appears in {d} chunk(s): idf = {math.log(1 + (N - d + 0.5) / (d + 0.5)):.2f}")

# %%
# 3. Dense search: TF-IDF vectors compressed by SVD (latent semantic analysis, the
# counting cousin of the word vectors in the NLP chapter). Chunks with similar wording get
# nearby vectors, even without exact word matches. Each chunk becomes a vector of 40 numbers.
tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True)
X = tfidf.fit_transform(chunks)
svd = TruncatedSVD(n_components=40, random_state=0)
dense = svd.fit_transform(X)
dense /= np.linalg.norm(dense, axis=1, keepdims=True) + 1e-12


# Score every chunk for a query: turn the query into a vector in the same way, then take the
# dot product with each chunk vector. All vectors have length 1, so this is cosine similarity.
def dense_scores(query):
    q = svd.transform(tfidf.transform([query]))[0]
    q /= np.linalg.norm(q) + 1e-12
    return dense @ q

# %%
# 4. Hybrid: reciprocal rank fusion (RRF) combines RANKS, not raw scores, so the two very
# different score scales do not need calibrating. A chunk gets 1 / (60 + position) from each
# ranking it appears in, and those are added up.
def ranking(scores):
    return list(np.argsort(-scores))


def rrf(*rankings, k=60):
    fused = Counter()
    for r in rankings:
        for pos, i in enumerate(r):
            fused[i] += 1 / (k + pos + 1)
    return [i for i, _ in fused.most_common()]


# By hand with two tiny rankings of chunks a, b, c. Chunk "b" is 2nd in one list and 1st in
# the other: 1/62 + 1/61 = 0.0325, which beats "a" (1st and 3rd: 1/61 + 1/63 = 0.0323).
print("fusion of ['a','b','c'] and ['b','c','a']:", rrf(["a", "b", "c"], ["b", "c", "a"]))


# Query expansion with a small hand-made thesaurus (see the NLP chapter). Production systems
# often let an LLM rewrite the question instead; the idea is the same: add the words the
# PASSAGE is likely to use.
THESAURUS = {
    "rnns": "recurrent", "exclusive": "xor", "neuron": "perceptron",
    "backward": "backpropagation", "verify": "check", "deployed": "deployment drift",
    "rare": "base rate prior", "opponent": "players", "unseen": "rare",
    "flopped": "fails", "cell": "variables", "remember": "memory",
}


def expand(query):
    extra = [THESAURUS[w] for w in re.findall(r"[a-z]+", query.lower()) if w in THESAURUS]
    return query + " " + " ".join(extra)


# 5. Rerank the top 10 with a more careful (and slower) scorer. Here: the fraction of query
# terms covered, plus a bonus for query word pairs that appear next to each other. Real
# systems use a cross-encoder model that reads the question and the passage together.
def rerank(query, candidates):
    q = tokens(query)
    pairs = set(zip(q, q[1:]))

    def score(i):
        t = chunk_tokens[i]
        coverage = len(set(q) & set(t)) / len(set(q))
        bigram = len(pairs & set(zip(t, t[1:])))
        return coverage + 0.5 * bigram + 0.1 * dense_scores(query)[i]

    return sorted(candidates, key=score, reverse=True)


# Several chunks can come from one document. For evaluation we want a ranking of documents,
# so keep each document only the first time it appears.
def doc_ranking(chunk_ranking):
    seen, out = set(), []
    for i in chunk_ranking:
        if chunk_doc[i] not in seen:
            seen.add(chunk_doc[i])
            out.append(chunk_doc[i])
    return out


# The searches we compare, each written as a small function from a question to a ranking.
def hybrid(q):
    return rrf(ranking(bm25_scores(q)), ranking(dense_scores(q)))


def hybrid_rerank(q):
    fused = hybrid(q)
    return rerank(q, fused[:10]) + fused[10:]


def expanded_hybrid(q):
    return rrf(ranking(bm25_scores(expand(q))), ranking(dense_scores(expand(q))))


# %%
# 6. Evaluate. recall@k = did the gold passage appear in the top k? MRR (mean reciprocal
# rank) = the average of 1 / rank of the gold passage (1.0 means it is always first).
# By hand: ranks 1, 2 and 4 give MRR = (1 + 1/2 + 1/4) / 3 = 0.58.
print("MRR for ranks 1, 2, 4:", round((1 + 1 / 2 + 1 / 4) / 3, 2))


def evaluate(search):
    hits1 = hits3 = 0
    rr = 0.0
    misses = []
    for q, gold in QUESTIONS:
        docs = doc_ranking(search(q))
        rank = docs.index(gold) + 1
        hits1 += rank <= 1
        hits3 += rank <= 3
        rr += 1 / rank
        if rank > 1:
            misses.append((q, gold, docs[0], rank))
    n = len(QUESTIONS)
    return hits1 / n, hits3 / n, rr / n, misses


systems = {
    "BM25 (keywords)": lambda q: ranking(bm25_scores(q)),
    "dense (LSA)": lambda q: ranking(dense_scores(q)),
    "hybrid (RRF)": hybrid,
    "hybrid + rerank": hybrid_rerank,
    "expanded + hybrid": expanded_hybrid,
}
print(f"\n{'system':18} recall@1  recall@3   MRR")
results = {}
for name, search in systems.items():
    r1, r3, mrr, misses = evaluate(search)
    results[name] = misses
    print(f"{name:18} {r1:8.2f}  {r3:8.2f}  {mrr:5.2f}")

# %%
# Show, for every question, at which rank each system put the right passage.
print("\nrank of the right passage for each question (1 = first):")
short = ["BM25", "dense", "RRF", "RRF+rr", "expanded"]
print(f"{'':46}" + "".join(f"{n:>10}" for n in short))
for q, gold in QUESTIONS:
    ranks = [doc_ranking(search(q)).index(gold) + 1 for search in systems.values()]
    print(f"{q[:44]:46}" + "".join(f"{r:>10}" for r in ranks))

# %%
# The hard questions share almost no words with their passage ("backward pass" vs
# "backpropagation"). BM25 cannot match words that are not there, and LSA trained on 43
# chunks has too little data to learn that they mean the same thing; neural embedding models
# trained on billions of sentences can. Rewriting the query with the passage's vocabulary
# helps every retriever. Fusion and reranking help on some questions and hurt on others:
# measure on YOUR questions before deciding.
# A warning about the last row: the thesaurus was written while looking at these twelve
# questions, so its near-perfect score is optimistic -- the same leakage as in the
# evaluation chapter. A fair test needs NEW questions.
# Try: write three more paraphrased questions, add them to QUESTIONS, and see which system
# finds them. Then remove one thesaurus entry at a time.
