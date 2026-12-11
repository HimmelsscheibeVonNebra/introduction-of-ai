# NumPy로 만드는 셀프 어텐션, 행렬 하나씩
# 토큰마다 질의 ("나는 무엇을 찾지?"), 키 ("나는 무엇을 담고 있지?"), 값 ("나는 무엇을
# 넘겨줄까?")을 만듭니다. 가중치는 질의와 키의 내적에 소프트맥스를 씌운 것입니다.
# 여기 숫자는 모두 무작위이고 학습되지 않았으므로, 뜻이 아니라 작동 방식(모양,
# 크기 조절, 헤드)을 공부합니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np

# 씨앗(seed)을 고정한 난수 생성기: 실행할 때마다 같은 숫자가 나옵니다.
rng = np.random.default_rng(0)
tokens = ["the", "robot", "picked", "up", "the", "red", "ball"]
T, d_model = len(tokens), 16                        # 토큰 7개, 토큰마다 숫자 16개
# X는 토큰 하나가 한 행인 표입니다. 임베딩 대신 무작위 숫자를 넣었습니다.
X = rng.normal(0, 1, (T, d_model))


# 한 축을 따라 하는 소프트맥스: 점수의 각 행을 합이 1인 가중치로 바꿉니다.
# 가장 큰 점수를 먼저 빼도 수학적으로는 결과가 같지만, exp()가 컴퓨터가 다루기에
# 너무 큰 수를 내는 일을 막아 줍니다.
def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


# 스케일드 닷 프로덕트 어텐션: 점수 = Q.K / sqrt(d_k), 소프트맥스, 그다음 값들의
# 가중 평균. causal=True이면 토큰이 뒤의 토큰을 볼 수 없습니다("마스크". 트랜스포머
# 장에서 자세히 설명합니다).
def attention(Q, K, V, causal=False):
    d_k = Q.shape[-1]
    scores = Q @ K.swapaxes(-1, -2) / np.sqrt(d_k)  # (T, T): 토큰 i가 토큰 j를 보는 점수
    if causal:
        future = np.triu(np.ones(scores.shape[-2:], dtype=bool), k=1)
        scores = np.where(future, -np.inf, scores)  # -inf는 소프트맥스를 거치면 가중치 0이 됩니다
    weights = softmax(scores)
    return weights @ V, weights


# %%
# 헤드 하나. 무작위 행렬 세 개가 각 임베딩을 숫자 8개짜리 질의, 키, 값으로 바꿉니다.
# 학습 전이므로 패턴에는 아직 뜻이 없습니다.
# (제너레이터 식이 행렬 세 개를 만들고, 그것을 이름 세 개로 풀어 담습니다.)
Wq, Wk, Wv = (rng.normal(0, d_model ** -0.5, (d_model, 8)) for _ in range(3))
Q, K, V = X @ Wq, X @ Wk, X @ Wv
print("shapes: X", X.shape, " Q/K/V", Q.shape)
out, w = attention(Q, K, V, causal=True)
print("output", out.shape)
print("\ncausal attention weights (row = token attending, columns = tokens attended to):")
print(" " * 8 + "".join(f"{t:>7}" for t in tokens))
for t, row in zip(tokens, w):
    print(f"{t:>8}" + "".join(f"{v:7.2f}" for v in row))
print("each row sums to 1:", np.allclose(w.sum(axis=1), 1), "; upper triangle is 0:", np.allclose(np.triu(w, 1), 0))

# %%
# 왜 sqrt(d_k)로 나눌까요? 먼저 소프트맥스가 큰 점수를 어떻게 다루는지 봅니다.
# 같은 점수를 10배 하면 가장 큰 것이 거의 모든 가중치를 가져갑니다.
for scale in [1, 10]:
    print(f"softmax of {scale} x [1, 2, 3] =", softmax(scale * np.array([1.0, 2.0, 3.0])).round(3))

# 무작위 d_k차원 벡터의 내적은 d_k가 커질수록 더 넓게 퍼집니다. 크기를 조절하지
# 않으면 소프트맥스가 원-핫 가중치를 내놓을 것입니다.
for d_k in [4, 64, 1024]:
    q, k = rng.normal(size=(1000, d_k)), rng.normal(size=(1000, d_k))
    raw = (q * k).sum(1)
    print(f"d_k={d_k:5}: std of q.k = {raw.std():6.1f}, after /sqrt(d_k) = {(raw / np.sqrt(d_k)).std():.2f}")

# %%
# 멀티헤드 어텐션: 숫자 4개짜리 헤드 4개가 나란히 돌며 각자 다른 종류의 관계를
# 배울 수 있고, 출력들을 이어 붙여 행렬 하나(Wo)로 섞습니다. "split"은 16개짜리
# 각 행을 4개씩 4조각으로 자르고 헤드 번호를 맨 앞으로 옮깁니다(lambda는 한 줄짜리 함수).
h, d_head = 4, d_model // 4
Wq, Wk, Wv = (rng.normal(0, d_model ** -0.5, (d_model, d_model)) for _ in range(3))
Wo = rng.normal(0, d_model ** -0.5, (d_model, d_model))
split = lambda M: M.reshape(T, h, d_head).transpose(1, 0, 2)      # (T, 16) -> (헤드 4개, T, 4)
heads, weights = attention(split(X @ Wq), split(X @ Wk), split(X @ Wv), causal=True)
merged = heads.transpose(1, 0, 2).reshape(T, d_model) @ Wo
print("\nmulti-head: per-head outputs", heads.shape, "-> merged", merged.shape)
print("what 'ball' attends to, head by head:")
for i in range(h):
    top = np.argsort(-weights[i, -1])[:2]
    print(f"  head {i}: " + ", ".join(f"{tokens[j]}({weights[i, -1, j]:.2f})" for j in top))

# %%
# 그림: 헤드 하나의 인과 가중치. 한 행이 질문하는 토큰 하나이고, 오른쪽 위
# 삼각형이 비어 있는 것은 어떤 토큰도 뒤의 토큰을 볼 수 없기 때문입니다.
fig, ax = plt.subplots(figsize=(5, 4.3))
ax.imshow(w, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(T), tokens, rotation=45)
ax.set_yticks(range(T), tokens)
ax.set_xlabel("attended to")
ax.set_ylabel("attending token")
ax.set_title("Causal attention weights (one head, untrained)")
fig.tight_layout()
fig.savefig("causal_weights.png", dpi=110)  # script-only

# %%
# 해 보기: attention()에서 "/ np.sqrt(d_k)"를 지우고 헤드 크기를 8 대신 256으로
# 바꿔 보세요. 가중치를 다시 출력하면 각 행이 어떻게 될까요?
