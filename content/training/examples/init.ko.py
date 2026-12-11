# 시작 가중치가 중요한 이유
# 층 10개를 지나는 신호는 가중치 행렬 10개와 곱해집니다.
# 가중치가 조금만 작으면 신호가 사라지고, 조금만 크면
# 폭발하거나 tanh 단위를 포화 상태로 밀어 넣습니다. Xavier와 He 초기화는
# 신호가 살아남도록 무작위 시작 가중치의 크기를 정해 줍니다.

# %%
import numpy as np

# 문제를 한 줄로: 같은 수를 열 번 곱합니다.
for factor in [0.5, 1.0, 2.0]:
    print(f"multiply by {factor} ten times: {factor ** 10:g}")

# %%
# 무작위 입력 1,000개를 단위 100개짜리 층 10개에 통과시킵니다.
# 실행할 때마다 같은 무작위 숫자(시드 0)
rng = np.random.default_rng(0)
x0 = rng.normal(0, 1, (1000, 100))


# 입력을 층에 통과시키면서 매 층 뒤에 출력이 얼마나 퍼져 있는지
# (표준편차)를 기록합니다.
def run(activation, scale_fn, layers=10, n=100):
    x = x0
    stds = []
    for _ in range(layers):
        W = rng.normal(0, 1, (n, n)) * scale_fn(n)    # 고른 크기의 무작위 가중치
        x = activation(x @ W)
        stds.append(x.std())                          # 출력이 얼마나 퍼져 있는지
    return stds


# ReLU: 음수는 0이 됩니다
def relu(z):
    return np.maximum(0, z)


# 무작위 시작 가중치의 크기를 정하는 네 가지 방법
inits = {
    "std 0.01": lambda n: 0.01,
    "std 1.0": lambda n: 1.0,
    "Xavier 1/sqrt(n)": lambda n: 1 / np.sqrt(n),
    "He sqrt(2/n)": lambda n: np.sqrt(2 / n),
}

# 건강한 신경망은 퍼짐이 1 근처로 유지됩니다. 0으로 줄지도, 폭발하지도 않습니다.
for act_name, act in [("tanh", np.tanh), ("ReLU", relu)]:
    print(f"\n{act_name}: standard deviation of the outputs at layers 1, 4, 7, 10")
    for init_name, scale in inits.items():
        stds = run(act, scale)
        print(f"  {init_name:17}" + " ".join(f"{s:9.2e}" for s in stds[::3]))

# %%
# 표준편차 1.0 가중치의 tanh는 위 표에서는 건강해 보이지만 거의 모든 단위가
# 포화되어 있습니다(|출력| > 0.99). 거기서 tanh의 기울기는 거의 0입니다.
# 표준편차 1.0 가중치로 tanh 층 10개에 입력을 통과시킵니다
x = x0
for _ in range(10):
    x = np.tanh(x @ rng.normal(0, 1, (100, 100)))
print(f"\ntanh, std 1.0: {np.mean(np.abs(x) > 0.99):.0%} of the units are saturated after 10 layers")

# %%
# 기울기도 같은 길을 거꾸로 갑니다. 10번째 층의 모든 출력에서 기울기 1로 시작해
# 층들을 거슬러 되돌려 보냅니다(역전파).
def gradient_stds(scale, layers=10, n=100):
    rng_g = np.random.default_rng(1)
    x = x0
    weights, outputs = [], []
    for _ in range(layers):
        W = rng_g.normal(0, 1, (n, n)) * scale
        x = np.tanh(x @ W)
        weights.append(W)
        outputs.append(x)
    grad = np.ones_like(x)
    stds = []
    for W, out in zip(reversed(weights), reversed(outputs)):
        grad = (grad * (1 - out ** 2)) @ W.T          # tanh를 거슬러 간 다음 W를 거슬러 갑니다
        stds.append(grad.std())
    return stds[::-1]                                 # 1층이 맨 앞


print("\ntanh: standard deviation of the gradient arriving at layers 1, 4, 7, 10")
for init_name, scale in [("std 0.01", 0.01), ("std 1.0", 1.0), ("Xavier 1/sqrt(n)", 0.1)]:
    stds = gradient_stds(scale)
    print(f"  {init_name:17}" + " ".join(f"{s:9.2e}" for s in stds[::3]))

# %%
# 왜 모든 가중치를 같은 값으로 시작하면 안 될까요? 그러면 은닉 단위가 모두 같은 것을 계산하고,
# 같은 기울기를 받으며, 영원히 서로의 복사본으로 남습니다.
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
Y = np.array([[0], [1], [1], [0]], dtype=float)
W1 = np.full((2, 3), 0.5)                             # 입력 2개 -> 은닉 단위 3개, 모두 0.5
W2 = np.full((3, 1), 0.5)
for step in range(500):
    h = np.tanh(X @ W1)
    out = 1 / (1 + np.exp(-(h @ W2)))
    d_out = (out - Y) / len(X)
    d_h = (d_out @ W2.T) * (1 - h ** 2)
    W2 -= 1.0 * h.T @ d_out
    W1 -= 1.0 * X.T @ d_h
print("\nW1 after 500 steps (one column per hidden unit):")
print(W1.round(3))
print("answers for XOR:", out[:, 0].round(2))

# %%
# 해 보기: 첫 번째 표에 시그모이드 신경망을 추가해 보세요. 어떤 초기화가
# 출력을 건강하게 유지하나요?
# 해 보기: W1을 0.5 대신 작은 무작위 숫자로 시작해 보세요. 이제 열이 서로 달라지나요?
