# 처음부터 만드는 검색 파이프라인: 키워드, 밀집, 하이브리드, 재순위화
# 검색 증강 생성(RAG)은 먼저 구절을 "찾고", 그다음 언어 모델이 그것을 보고 답하게 합니다. 답은 찾아낸
# 것보다 좋을 수 없으므로, 이 예제는 찾는 부분을 만들고 잽니다. 작은 문서 모음을 청크로 나누고,
# BM25(키워드)와 밀집 LSA 벡터(의미)로 검색하고, 두 순위를 합치고, 상위 결과를 재순위화한 뒤,
# 직접 쓴 질문들로 변형마다 recall@k와 MRR을 계산합니다.

# %%
import math
import re
from collections import Counter

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

# 작은 "강의 안내서"입니다. 이 과목의 주제에 대해 직접 쓴 구절들입니다. 딕셔너리이고, 키(예: "turing")는
# 문서의 이름, 값은 그 글입니다.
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
# 질문과, 그 질문에 답이 있는 구절(정답 라벨)입니다. 어떤 질문은 구절과 단어가 겹치고, 어떤 질문은 실제
# 사용자처럼 바꿔 말한 것입니다.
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
# 1. 청킹. 진짜 문서는 길어서, 단어 창으로 겹치게 잘라 청크 하나가 임베딩하고 인용하기에 알맞게 작도록
# 합니다. 먼저 손으로 작은 경우를 봅니다. 단어 10개, 창 크기 5, 겹침 2. 창은 매번 5 - 2 = 3단어씩 움직입니다.
def chunk(text, size=24, overlap=8):
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]


for piece in chunk("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10", size=5, overlap=2):
    print("  tiny chunk:", piece)

# 이제 모든 문서를 청크로 나눕니다. chunk_doc은 각 청크가 어느 문서에서 왔는지 기억해 둡니다.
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
# 2. 키워드 검색: 검색 엔진의 표준 순위 함수인 BM25입니다. 청크는 질문의 단어를 포함할수록 점수가 오르고,
# 드문 단어일수록 더 쳐 줍니다. 먼저 글을 정리합니다. 소문자로 바꾸고, 글자와 숫자만 남기고, "the" 같은
# 짧은 불용어(stop word)는 버립니다.
STOP = set("a an the of and or to in is it its on for with by as at be are was were that this from when what which who how why do does can not".split())


def tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


# BM25에 필요한 숫자를 준비합니다. 청크별 단어 목록, 청크 수 N, 평균 청크 길이, 그리고 df(그 단어가
# 들어 있는 청크의 수, 문서 빈도)입니다.
chunk_tokens = [tokens(c) for c in chunks]
N = len(chunks)
avg_len = sum(len(t) for t in chunk_tokens) / N
df = Counter(w for t in chunk_tokens for w in set(t))


# 질문 하나에 대한 모든 청크의 BM25 점수입니다. 질문의 단어가 청크에 있으면 idf(그 단어가 얼마나
# 드문가)에 빈도 항을 곱해 더합니다. 빈도 항은 포화되어서 열 번 반복된 단어가 열 배로 계산되지
# 않고, 긴 청크일수록 줄어듭니다(b가 이를 조절합니다).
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


# 단어 하나로 손계산을 합니다. 청크 1개에만 있는 단어는 10개에 있는 단어보다 드물어서 idf가
# 더 큽니다. 여기서 idf = ln(1 + (N - df + 0.5) / (df + 0.5))입니다.
for word in ["xor", "attention", "model"]:
    d = df.get(word, 0)
    print(f"  '{word}' appears in {d} chunk(s): idf = {math.log(1 + (N - d + 0.5) / (d + 0.5)):.2f}")

# %%
# 3. 밀집 검색: TF-IDF 벡터를 SVD로 압축합니다(잠재 의미 분석, 자연어처리 장의 단어 벡터와 사촌 격인
# 세는 방식의 방법). 단어 구성이 비슷한 청크는 정확히 같은 단어가 없어도 가까운 벡터가 됩니다.
# 청크마다 숫자 40개짜리 벡터가 됩니다.
tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True)
X = tfidf.fit_transform(chunks)
svd = TruncatedSVD(n_components=40, random_state=0)
dense = svd.fit_transform(X)
dense /= np.linalg.norm(dense, axis=1, keepdims=True) + 1e-12


# 질문에 대해 모든 청크의 점수를 매깁니다. 질문도 같은 방법으로 벡터로 바꾸고, 청크 벡터마다 내적을
# 구합니다. 모든 벡터의 길이가 1이라서 이 내적이 코사인 유사도입니다.
def dense_scores(query):
    q = svd.transform(tfidf.transform([query]))[0]
    q /= np.linalg.norm(q) + 1e-12
    return dense @ q

# %%
# 4. 하이브리드: 상호 순위 융합(RRF)은 점수 자체가 아니라 "순위"를 합칩니다. 그래서 전혀 다른 두
# 점수 척도를 맞출 필요가 없습니다. 청크는 자기가 나타난 순위마다 1 / (60 + 위치)를 받고, 그것들을
# 더합니다.
def ranking(scores):
    return list(np.argsort(-scores))


def rrf(*rankings, k=60):
    fused = Counter()
    for r in rankings:
        for pos, i in enumerate(r):
            fused[i] += 1 / (k + pos + 1)
    return [i for i, _ in fused.most_common()]


# 청크 a, b, c의 작은 순위 두 개로 손계산을 합니다. 청크 "b"는 한 목록에서 2등, 다른 목록에서
# 1등이라 1/62 + 1/61 = 0.0325로, "a"(1등과 3등: 1/61 + 1/63 = 0.0323)를 앞섭니다.
print("fusion of ['a','b','c'] and ['b','c','a']:", rrf(["a", "b", "c"], ["b", "c", "a"]))


# 직접 만든 작은 유의어 사전으로 질의를 확장합니다(자연어처리 장 참고). 실제 시스템은 LLM이 질문을
# 다시 쓰게 하는 경우가 많지만 생각은 같습니다. "구절"이 쓸 법한 단어를 질문에 덧붙입니다.
THESAURUS = {
    "rnns": "recurrent", "exclusive": "xor", "neuron": "perceptron",
    "backward": "backpropagation", "verify": "check", "deployed": "deployment drift",
    "rare": "base rate prior", "opponent": "players", "unseen": "rare",
    "flopped": "fails", "cell": "variables", "remember": "memory",
}


def expand(query):
    extra = [THESAURUS[w] for w in re.findall(r"[a-z]+", query.lower()) if w in THESAURUS]
    return query + " " + " ".join(extra)


# 5. 상위 10개를 더 꼼꼼한(그리고 더 느린) 채점기로 재순위화합니다. 여기서는 질문의 단어를 얼마나
# 덮는지의 비율에, 질문의 단어 쌍이 나란히 나오면 보너스를 더합니다. 실제 시스템은 질문과 구절을
# 함께 읽는 크로스 인코더 모델을 씁니다.
def rerank(query, candidates):
    q = tokens(query)
    pairs = set(zip(q, q[1:]))

    def score(i):
        t = chunk_tokens[i]
        coverage = len(set(q) & set(t)) / len(set(q))
        bigram = len(pairs & set(zip(t, t[1:])))
        return coverage + 0.5 * bigram + 0.1 * dense_scores(query)[i]

    return sorted(candidates, key=score, reverse=True)


# 한 문서에서 청크가 여러 개 나올 수 있습니다. 평가에는 문서의 순위가 필요하므로, 각 문서는 처음
# 나타날 때만 남깁니다.
def doc_ranking(chunk_ranking):
    seen, out = set(), []
    for i in chunk_ranking:
        if chunk_doc[i] not in seen:
            seen.add(chunk_doc[i])
            out.append(chunk_doc[i])
    return out


# 비교할 검색들입니다. 각각 질문을 받아 순위를 돌려주는 작은 함수입니다.
def hybrid(q):
    return rrf(ranking(bm25_scores(q)), ranking(dense_scores(q)))


def hybrid_rerank(q):
    fused = hybrid(q)
    return rerank(q, fused[:10]) + fused[10:]


def expanded_hybrid(q):
    return rrf(ranking(bm25_scores(expand(q))), ranking(dense_scores(expand(q))))


# %%
# 6. 평가. recall@k = 정답 구절이 상위 k개 안에 있었나? MRR(평균 역순위) = 정답 구절의 1 / 순위의
# 평균입니다(1.0이면 늘 1등). 손계산: 순위 1, 2, 4이면 MRR = (1 + 1/2 + 1/4) / 3 = 0.58.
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
# 질문마다 각 시스템이 정답 구절을 몇 등에 놓았는지 보여 줍니다.
print("\nrank of the right passage for each question (1 = first):")
short = ["BM25", "dense", "RRF", "RRF+rr", "expanded"]
print(f"{'':46}" + "".join(f"{n:>10}" for n in short))
for q, gold in QUESTIONS:
    ranks = [doc_ranking(search(q)).index(gold) + 1 for search in systems.values()]
    print(f"{q[:44]:46}" + "".join(f"{r:>10}" for r in ranks))

# %%
# 어려운 질문들은 구절과 겹치는 단어가 거의 없습니다("backward pass"와 "backpropagation"). BM25는 없는
# 단어를 맞출 수 없고, 청크 43개로 학습한 LSA는 둘이 같은 뜻이라는 것을 배우기에 데이터가 너무
# 적습니다. 수십억 문장으로 학습한 신경망 임베딩 모델은 그것을 해냅니다. 질문을 구절이 쓰는
# 어휘로 다시 쓰면 모든 검색기가 좋아집니다. 융합과 재순위화는 어떤 질문에는 도움이 되고 어떤
# 질문에는 해가 되니, 결정하기 전에 "여러분의" 질문으로 재 보세요.
# 마지막 줄에 대한 경고: 유의어 사전은 이 열두 질문을 보면서 만들었으므로 거의 완벽한 점수는
# 낙관적입니다. 평가 장에서 본 것과 같은 누수입니다. 공정한 시험에는 "새" 질문이 필요합니다.
# 해 보기: 바꿔 쓴 질문 세 개를 더 만들어 QUESTIONS에 넣고 어느 시스템이 찾는지 보세요. 그다음 유의어
# 사전 항목을 하나씩 지워 보세요.
