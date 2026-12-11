# 손으로 하는 역전파: 손실 함수에서 XOR까지
# 먼저 "추측이 얼마나 틀렸나?"를 숫자 하나로 바꾸는 손실 함수 두 개를 봅니다.
# 그다음 작은 단계 네 개로 된 계산에서 기울기를 손으로 거꾸로 전달합니다.
# 그다음 은닉층이 하나인 신경망이 XOR을 배웁니다. 순전파와
# 역전파(층마다 연쇄 법칙)를 직접 쓰고, 모든 기울기를
# 수치 미분과 비교해 확인합니다.

# %%
import numpy as np

# %%
# 손실 함수 1, 숫자를 예측할 때(회귀): 제곱 오차.
# 정답은 5입니다. 3이라고 추측하면 2만큼 틀렸으므로 손실은 2 * 2 = 4입니다.
for guess in (3.0, 4.5, 5.0):
    print(f"right answer 5, guess {guess}: squared error = {(guess - 5) ** 2}")

# 손실 함수 2, 클래스를 고를 때(분류): 교차 엔트로피.
# 신경망이 정답에 준 확률의 -log입니다. 자신 있게 맞히면
# 손실이 거의 없고, 자신 있게 틀리면 손실이 아주 큽니다.
for p_right in (0.9, 0.5, 0.1, 0.01):
    print(f"probability given to the right answer {p_right:4}: cross-entropy = {-np.log(p_right):.3f}")

# 작은 그래프: 예측 = w*x + b, 오차 = 예측 - y, 손실 = 오차^2
x, y = 2.0, 5.0          # 예제 하나: 입력은 2, 정답은 5
w, b = 3.0, 1.0          # 현재의 가중치와 편향

# 순전파, 노드 하나씩
wx = w * x
pred = wx + b
err = pred - y
loss = err ** 2
print(f"forward : w*x = {wx}, + b = {pred}, - y = {err}, squared = {loss}")

# 역전파: 손실에서 1로 시작해서 각 노드의 국소 기울기를 차례로 곱합니다
d_err = 1.0 * 2 * err        # 제곱 노드: 기울기는 2 * err
d_pred = d_err * 1           # "y 빼기" 노드: 기울기를 그대로 넘깁니다
d_b = d_pred * 1             # 덧셈 노드: 기울기를 두 입력에 그대로 복사합니다
d_wx = d_pred * 1
d_w = d_wx * x               # 곱셈 노드: 반대쪽 입력을 곱합니다
print(f"backward: dL/derr = {d_err}, dL/dpred = {d_pred}, dL/db = {d_b}, dL/dw = {d_w}")

# dL/dw를 수치로 확인합니다: w를 아주 조금 올렸다 내려서 손실을 비교합니다
h = 1e-4
numeric = (((w + h) * x + b - y) ** 2 - ((w - h) * x + b - y) ** 2) / (2 * h)
print(f"numerical dL/dw = {numeric:.4f}")

# %%
# 이제 XOR입니다. 퍼셉트론 하나로는 배울 수 없지만, 단위 4개짜리 은닉층이면 가능합니다.
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
Y = np.array([[0], [1], [1], [0]], dtype=float)

rng = np.random.default_rng(1)   # 0을 시도해 보세요: 학습이 지역 최솟값에 갇힙니다
params = {
    "W1": rng.normal(0, 1, (2, 4)), "b1": np.zeros(4),
    "W2": rng.normal(0, 1, (4, 1)), "b2": np.zeros(1),
}


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def forward(p, X):
    h_pre = X @ p["W1"] + p["b1"]          # 예제 4개 x 은닉 단위 4개
    h = np.tanh(h_pre)                     # 은닉층
    out = sigmoid(h @ p["W2"] + p["b2"])   # 답이 1일 확률
    return h, out


def loss_of(p):
    _, out = forward(p, X)
    eps = 1e-12                            # log(0)을 피합니다
    return float(-np.mean(Y * np.log(out + eps) + (1 - Y) * np.log(1 - out + eps)))


# 연쇄 법칙으로 구하는 손실의 기울기, 출력에서 입력 쪽으로 거슬러 갑니다
def backward(p):
    h, out = forward(p, X)
    n = len(X)
    d_logit = (out - Y) / n                # 시그모이드와 교차 엔트로피가 깔끔하게 합쳐집니다
    grads = {"W2": h.T @ d_logit, "b2": d_logit.sum(axis=0)}
    d_h = d_logit @ p["W2"].T              # 출력층을 거슬러 갑니다
    d_hpre = d_h * (1 - h ** 2)            # tanh를 거슬러 갑니다(기울기는 1 - tanh^2)
    grads["W1"] = X.T @ d_hpre
    grads["b1"] = d_hpre.sum(axis=0)
    return grads


# %%
# 기울기 확인: 모든 매개변수에서 역전파와 수치 미분을 비교합니다.
def numerical_grad(p, name, eps=1e-5):
    g = np.zeros_like(p[name])
    for idx in np.ndindex(p[name].shape):
        old = p[name][idx]
        p[name][idx] = old + eps
        up = loss_of(p)
        p[name][idx] = old - eps
        down = loss_of(p)
        p[name][idx] = old                 # 원래 값을 되돌려 놓습니다
        g[idx] = (up - down) / (2 * eps)
    return g


analytic = backward(params)
for name in params:
    num = numerical_grad(params, name)
    rel = np.abs(num - analytic[name]).max() / (np.abs(num).max() + 1e-12)
    print(f"{name}: largest relative difference {rel:.2e}")

# %%
# 학습: 학습률 1.0으로 경사하강법 2,000걸음
lr = 1.0
for step in range(1, 2001):
    grads = backward(params)
    for name in params:
        params[name] -= lr * grads[name]
    if step in (1, 100, 500, 2000):
        print(f"step {step:4}  loss {loss_of(params):.4f}")

_, out = forward(params, X)
for xi, p in zip(X, out[:, 0]):
    print(f"XOR{tuple(int(v) for v in xi)} -> {p:.3f}")

# %%
# 은닉층은 무엇을 배웠을까요? 단위 4개가 네 꼭짓점을
# 직선 하나로 두 클래스를 가를 수 있는 새 표현으로 바꿔 놓습니다.
h, _ = forward(params, X)
print("hidden representation (one row per input):")
print(h.round(2))

# %%
# 해 보기: default_rng(0)으로 시작해 보세요. 손실이 약 0.35에서 멈추고 답 두 개가
# 0.5 근처에 머뭅니다. 경사하강법은 지역 최솟값만 찾습니다. 은닉 단위 8개로 해 보세요.
