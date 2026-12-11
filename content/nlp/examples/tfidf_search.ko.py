# Bag of words와 TF-IDF: 아주 작은 검색 엔진
# 문서는 단어를 세면 벡터가 됩니다. TF-IDF는 그 개수를 가중치로 바꿔서, 어디에나
# 나오는 단어는 조금만, 드물고 특징적인 단어는 크게 반영합니다. 둘 다 써서 문서
# 세 개를 검색해 봅니다.

# %%
import numpy as np

docs = [
    "the robot cleans the floor",
    "the robot learns to walk",
    "the cat sleeps on the floor",
]
# 문서마다 단어로 나누고, 서로 다른 단어를 한 번씩만 모아 어휘 목록을 만듭니다.
tokens = [d.split() for d in docs]
vocab = sorted({w for t in tokens for w in t})
print("vocabulary:", vocab)


# 표를 출력하는 작은 도우미 함수: 문서가 한 행, 단어가 한 열.
def show(table, fmt):
    print(" " * 6 + "".join(f"{w:>7}" for w in vocab))
    for i, row in enumerate(table):
        print(f"doc {i} " + "".join(format(x, fmt).rjust(7) for x in row))


# %%
# Bag of words: 문서마다 각 단어가 몇 번 나오는지 셉니다.
# 단어 순서는 버립니다. 단어들을 가방에 넣고 흔든 것과 같습니다.
counts = np.array([[t.count(w) for w in vocab] for t in tokens])
print("bag of words (counts):")
show(counts, "d")

# %%
# TF (단어 빈도): 문서 전체에서 그 단어가 차지하는 비율.
tf = counts / counts.sum(axis=1, keepdims=True)

# IDF (역문서 빈도): log(N / 그 단어가 들어 있는 문서 수).
# 모든 문서에 있는 단어는 log(3/3) = 0, 한 문서에만 있는 단어는 log(3)입니다.
N = len(docs)
df = (counts > 0).sum(axis=0)
idf = np.log(N / df)
for w, d_, i_ in zip(vocab, df, idf):
    print(f"{w:7} in {d_} of {N} documents -> idf = log({N}/{d_}) = {i_:.3f}")

tfidf = tf * idf
print("\nTF-IDF weights:")
show(tfidf, ".3f")


# %%
# 검색: 질문(query)을 같은 종류의 벡터로 바꾼 뒤, 코사인 유사도로 모든 문서와
# 비교합니다 (1 = 같은 방향, 0 = 공통 단어 없음).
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
# 해 보기: 네 번째 문서 "the robot sleeps"를 추가하고 "the robot"을 다시
# 검색해 보세요. 어떤 숫자가 바뀌나요? 문서 하나를 추가하면 왜 다른 문서에 있는
# 단어들의 IDF까지 바뀔까요?
