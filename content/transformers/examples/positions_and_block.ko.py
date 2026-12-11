# 위치 정보와 트랜스포머 블록 하나, 한 단계씩
# 어텐션만으로는 "dog bites man"과 "man bites dog"를 구별하지 못합니다. 그것을 보이고,
# 위치 벡터를 더해서 고친 다음, 문장 하나를 트랜스포머 블록 하나에 통째로 통과시키며
# 숫자와 모양이 어떻게 바뀌는지 지켜봅니다.

# %%
import numpy as np

# 씨앗(seed)을 고정한 난수 생성기: 실행할 때마다 같은 숫자가 나옵니다.
rng = np.random.default_rng(1)
d = 8                                                            # 토큰 하나당 숫자 개수
# 딕셔너리: 단어마다 무작위 숫자 8개짜리 벡터를 줍니다. 학습된 임베딩을 대신하며,
# 같은 단어는 언제나 같은 벡터를 갖습니다.
emb = {w: rng.normal(0, 1, d) for w in ["dog", "bites", "man"]}
# 토큰을 질의, 키, 값으로 바꾸는 행렬들 (여기서는 무작위).
Wq, Wk, Wv = (rng.normal(0, d ** -0.5, (d, d)) for _ in range(3))


# 마지막 축을 따라 하는 소프트맥스: 점수를 넣으면 합이 1인 가중치가 나옵니다.
def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


# 어텐션 장에서 본 보통의 셀프 어텐션 (헤드 하나, 마스크 없음).
def attention(X):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    weights = softmax(Q @ K.T / np.sqrt(d))
    return weights @ V


# %%
# 같은 단어를 다른 순서로 놓은 문장 두 개. 단어 벡터를 토큰 하나가 한 행인 표로
# 쌓아 어텐션을 돌리고, 두 문장에서 "dog"에 대해 무엇이 나오는지 비교합니다.
s1 = ["dog", "bites", "man"]
s2 = ["man", "bites", "dog"]
out1 = attention(np.array([emb[w] for w in s1]))
out2 = attention(np.array([emb[w] for w in s2]))

# 어텐션은 각 문장에서 "dog"에 대해 무엇을 내놓을까요?
dog1 = out1[s1.index("dog")]
dog2 = out2[s2.index("dog")]
print("'dog' in 'dog bites man':", dog1[:4].round(3), "...")
print("'dog' in 'man bites dog':", dog2[:4].round(3), "...")
print("identical?", np.allclose(dog1, dog2))


# %%
# 원래 트랜스포머 논문의 사인파 위치 벡터: 위치마다 속도가 다른 사인·코사인 파동의
# 고유한 무늬를 줍니다. 속도가 다르게 도는 시계 바늘처럼, 어떤 두 위치도 같아 보이지
# 않습니다. 행 = 위치, 열 = 8개 숫자 중 하나.
def positions(T, d):
    P = np.zeros((T, d))
    for pos in range(T):
        for i in range(0, d, 2):
            angle = pos / 10000 ** (i / d)
            P[pos, i] = np.sin(angle)
            P[pos, i + 1] = np.cos(angle)
    return P


P = positions(3, d)
print("position vectors (row = position 0, 1, 2):")
print(P.round(2))

# 각 단어 벡터에 위치 벡터를 더한 뒤 어텐션을 다시 돌립니다.
out1 = attention(np.array([emb[w] for w in s1]) + P)
out2 = attention(np.array([emb[w] for w in s2]) + P)
dog1, dog2 = out1[s1.index("dog")], out2[s2.index("dog")]
print("\nwith positions added:")
print("'dog' in 'dog bites man':", dog1[:4].round(3), "...")
print("'dog' in 'man bites dog':", dog2[:4].round(3), "...")
print("identical?", np.allclose(dog1, dog2))


# %%
# "dog bites man"을 위한 트랜스포머 블록 하나. 1부: 층 정규화는 토큰마다 숫자들의
# 평균이 0, 퍼짐이 1이 되도록 크기를 조절합니다.
def layer_norm(x):
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    return (x - mean) / (std + 1e-5)


X = np.array([emb[w] for w in s1]) + P
h = layer_norm(X)
print("input X:", X.shape, "(3 tokens x 8 numbers)")
print(f"token 0 before layer norm: mean {X[0].mean():.2f}, std {X[0].std():.2f}")
print(f"token 0 after layer norm : mean {h[0].mean():.2f}, std {h[0].std():.2f}")

# %%
# 2부: 어텐션으로 토큰들이 정보를 주고받습니다. 잔차 연결은 결과를 입력에 대체하지
# 않고 입력에 더합니다.
a = attention(h)
x = X + a
print("first 4 numbers of 'dog':")
print("  input     ", X[0, :4].round(2))
print("  attention ", a[0, :4].round(2))
print("  sum       ", x[0, :4].round(2))

# %%
# 3부: MLP는 토큰마다 따로 일합니다. 숫자를 8개에서 32개로 넓히고, 음수를 0으로 만들고
# (ReLU), 32개에서 8개로 다시 좁힌 뒤 더합니다 (두 번째 잔차).
W1 = rng.normal(0, d ** -0.5, (d, 4 * d))
W2 = rng.normal(0, (4 * d) ** -0.5, (4 * d, d))
hidden = np.maximum(layer_norm(x) @ W1, 0)
y = x + hidden @ W2
print("after attention + residual:", x.shape)
print("inside the MLP            :", hidden.shape)
print("block output              :", y.shape, "<- same shape as the input, so blocks can be stacked")
print("weights in this block     :", Wq.size + Wk.size + Wv.size + W1.size + W2.size)

# %%
# 4부: 인과 마스크. 글을 왼쪽에서 오른쪽으로 쓰는 모델은 뒤의 토큰을 미리 보면 안
# 됩니다. 점수표를 구하고, 대각선 위쪽 점수를 모두 마이너스 무한대로 바꾸면, 소프트맥스가
# 그것을 가중치 0으로 만듭니다.
scores = (h @ Wq) @ (h @ Wk).T / np.sqrt(d)
future = np.triu(np.ones((3, 3), dtype=bool), k=1)      # 대각선 위쪽이 True
open_weights = softmax(scores)
causal_weights = softmax(np.where(future, -np.inf, scores))
print("weights without a mask (rows = dog, bites, man):")
print(open_weights.round(2))
print("weights with the causal mask:")
print(causal_weights.round(2))
print("'dog' is the first token, so with the mask it can only look at itself:", causal_weights[0].round(2))

# %%
# 해 보기: 네 번째 문장 "bites dog man"을 만들어, 위치 정보가 있을 때 "dog"가 또 다른
# 벡터를 갖는지 확인해 보세요. 그다음 위치 벡터를 10배 작게 만들어(P / 10) 보세요.
# 두 "dog" 벡터가 더 가까워질까요?
