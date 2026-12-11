# 단어 벡터를 만드는 두 방법: 세기(PPMI + SVD)와 예측하기(word2vec)
# "단어는 그 단어와 함께 다니는 단어들로 알 수 있다" (J. R. 퍼스, 1957).
# 두 방법 모두 단어와 함께 나오는 이웃 단어들을 짧은 숫자 목록으로 바꿔서,
# 비슷하게 쓰이는 단어가 비슷한 벡터를 갖게 합니다.

# %%
import numpy as np

# 문장 틀(템플릿)로 가짜 말뭉치를 만듭니다. 단어는 동물, 음식, 도시 세 종류이지만
# 방법들에게는 아무도 그 사실을 알려 주지 않습니다.
rng = np.random.default_rng(0)
animals = ["cat", "dog", "horse", "rabbit", "tiger"]
foods = ["rice", "bread", "noodles", "apple", "soup"]
cities = ["seoul", "busan", "paris", "tokyo", "london"]
templates = [
    "the {a} chased the {b}", "a {a} sleeps near the {b}", "my {a} is hungry",
    "i ate {f} for lunch", "the {f} tastes good", "we cooked {f} at home",
    "she flew to {c} today", "{c} is a large city", "i live in {c} now",
]
# 문장은 단어 리스트가 됩니다. 틀을 무작위로 고르고, {빈칸}을 무작위 단어로 채운 뒤,
# 띄어쓰기에서 잘라 냅니다.
sentences = []
for _ in range(3000):
    t = templates[rng.integers(len(templates))]
    sentences.append(t.format(a=rng.choice(animals), b=rng.choice(animals),
                              f=rng.choice(foods), c=rng.choice(cities)).split())
# 구조를 조금 더 넣습니다. 어떤 동물에게는 좋아하는 음식이 있습니다.
favourites = [("rabbit", "apple"), ("horse", "apple"), ("dog", "bread"), ("cat", "soup")]
for _ in range(600):
    a, f = favourites[rng.integers(len(favourites))]
    sentences.append(f"the {a} ate the {f}".split())
# 어휘는 서로 다른 모든 단어이고, idx는 단어를 행 번호로 바꿔 줍니다.
vocab = sorted({w for s in sentences for w in s})
idx = {w: i for i, w in enumerate(vocab)}
V = len(vocab)
print(f"{len(sentences)} sentences, {V} distinct words, e.g. {' '.join(sentences[0])!r}")

# %%
# 방법 1, 1단계: 동시발생 표. C[i, j]는 단어 j가 단어 i의 앞뒤 2칸 안에
# 몇 번 나왔는지 셉니다.
C = np.zeros((V, V))
for s in sentences:
    for i, w in enumerate(s):
        for j in range(max(0, i - 2), min(len(s), i + 3)):
            if j != i:
                C[idx[w], idx[s[j]]] += 1

# 2단계: PPMI. 날 것의 횟수는 "the" 같은 흔한 단어가 지배합니다.
# PMI는 "이 두 단어가 우연히 기대되는 것보다 더 자주 만나는가?"를 묻습니다.
total = C.sum()
pmi = np.log((C * total) / (C.sum(1, keepdims=True) * C.sum(0, keepdims=True)) + 1e-12)
ppmi = np.maximum(pmi, 0)                         # 양수 부분만 남깁니다
row = idx["rabbit"]
print("rabbit's top neighbours by raw count:", [vocab[j] for j in np.argsort(-C[row])[:4]])
print("rabbit's top neighbours by PPMI     :", [vocab[j] for j in np.argsort(-ppmi[row])[:4]])

# 3단계: SVD가 42개 숫자짜리 행을, 정보를 가장 많이 지키는 10개 숫자로 압축합니다.
U, S, _ = np.linalg.svd(ppmi)
vec_count = U[:, :10] * S[:10]
print("word vectors:", vec_count.shape)


# 코사인 유사도로 가장 가까운 이웃을 찾습니다.
def neighbours(vecs, word, k=4):
    v = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    sims = v @ v[idx[word]]
    order = [i for i in np.argsort(-sims) if vocab[i] != word][:k]
    return [(vocab[i], round(float(sims[i]), 2)) for i in order]


print("\nPPMI + SVD neighbours:")
for w in ["rabbit", "apple", "rice", "seoul"]:
    print(f"  {w:6} -> {neighbours(vec_count, w)}")

# %%
# 방법 2: 네거티브 샘플링 skip-gram(word2vec). 실제로 나온 (단어, 문맥) 쌍마다
# 두 벡터를 끌어당기고, 무작위로 뽑은 "부정" 단어 5개와는 밀어냅니다.
D, lr, k_neg = 10, 0.05, 5
W_in = rng.normal(0, 0.1, (V, D))                 # 임베딩 계층: 단어마다 한 행
W_out = np.zeros((V, D))                          # 문맥으로 쓰인 단어의 벡터
pairs = [(idx[w], idx[s[j]]) for s in sentences for i, w in enumerate(s)
         for j in range(max(0, i - 2), min(len(s), i + 3)) if j != i]
counts = np.bincount([c for _, c in pairs], minlength=V) ** 0.75
neg_p = counts / counts.sum()                     # 부정 단어는 빈도^0.75에 비례해 뽑습니다
print(f"{len(pairs)} (word, context) pairs")


# 시그모이드는 어떤 숫자든 0~1 사이로 눌러 줍니다. 확률처럼 읽을 수 있습니다.
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# 1 에폭 = 모든 (단어, 문맥) 쌍을 무작위 순서로 한 번 훑는 것.
for epoch in range(3):
    loss = 0.0
    for n in rng.permutation(len(pairs)):
        w, c = pairs[n]
        # 이 쌍에 쓸 무작위 "부정" 단어 5개를 뽑습니다.
        negs = rng.choice(V, size=k_neg, p=neg_p)
        targets = np.concatenate([[c], negs])
        labels = np.array([1.0] + [0.0] * k_neg)     # 1 = 실제로 함께 나옴, 0 = 무작위
        scores = sigmoid(W_out[targets] @ W_in[w])   # "함께 나왔다"고 예측한 확률
        g = scores - labels                          # 각 추측이 얼마나 틀렸는지
        loss -= np.log(scores[0] + 1e-9) + np.sum(np.log(1 - scores[1:] + 1e-9))
        # 다음에는 덜 틀리도록 벡터를 조금 움직입니다.
        grad_in = g @ W_out[targets]
        W_out[targets] -= lr * np.outer(g, W_in[w])
        W_in[w] -= lr * grad_in
    print(f"epoch {epoch + 1}: average loss per pair {loss / len(pairs):.3f}")

print("\nword2vec neighbours:")
for w in ["rabbit", "apple", "rice", "seoul"]:
    print(f"  {w:6} -> {neighbours(W_in, w)}")

# %%
# 두 방법 모두 어떤 단어가 동물, 음식, 도시인지 듣지 못했습니다. 문장에서 같은
# 자리에 들어가는 단어끼리 가까워졌을 뿐입니다.
# 해 보기: 창 크기를 2에서 1이나 4로 바꿔 보세요(위의 "- 2"와 "+ 3"). 도시에도
# 좋아하는 음식을 붙여 봐도 좋습니다. 이웃이 어떻게 달라지나요?
