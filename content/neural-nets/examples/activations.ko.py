# 활성화 함수: 신경망에 왜 "꺾임"이 필요한가
# 층은 곱하고 더할 뿐이어서 직선 같은 연산입니다. 직선 연산 두 개를
# 이어 붙여도 여전히 직선 하나입니다. 활성화 함수가
# 꺾임을 더해 주고, 꺾임이 많이 모이면 거의 어떤 모양이든 그릴 수 있습니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
from math import erf

import matplotlib.pyplot as plt
import numpy as np


# 자주 쓰는 활성화 함수들을 NumPy로 작성합니다
# step: 입력이 0보다 크면 1, 아니면 0 (원래의 퍼셉트론)
def step(z):
    return (z > 0).astype(float)


# sigmoid: 어떤 숫자든 0과 1 사이로 눌러 담는 매끄러운 S자 곡선
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# ReLU: 양수는 그대로 두고 음수는 0으로 바꿉니다
def relu(z):
    return np.maximum(0, z)


# GELU: ReLU의 매끄러운 친척으로 트랜스포머에서 씁니다 (v 곱하기 종 모양 곡선이 v 아래일 확률)
def gelu(z):
    return np.array([v * 0.5 * (1 + erf(v / np.sqrt(2))) for v in z])


# 같은 입력 다섯 개에 모든 함수를 적용해서 비교합니다
z = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
print("z       ", z)
print("step    ", step(z))
print("sigmoid ", sigmoid(z).round(3))
print("tanh    ", np.tanh(z).round(3))
print("ReLU    ", relu(z))
print("GELU    ", gelu(z).round(3))

# %%
# 꺾임이 없으면 두 층이 하나로 합쳐집니다.
# 1층은 3을 곱하고 2층은 2를 곱합니다. 합치면 그냥 "6을 곱하기"입니다.
x = np.array([1.0, 2.0, 5.0])
print("two layers:", 2 * (3 * x), "  one layer:", 6 * x)

# 행렬도 마찬가지입니다. W2 @ (W1 @ v)는 (W2 @ W1) @ v와 같습니다.
W1 = np.array([[1.0, 2.0],
               [0.0, 1.0]])
W2 = np.array([[2.0, 0.0],
               [1.0, 3.0]])
v = np.array([1.0, -1.0])
print("W2 @ (W1 @ v) =", W2 @ (W1 @ v), "   (W2 @ W1) @ v =", (W2 @ W1) @ v)

# 사이에 ReLU를 넣으면 이 지름길이 더는 통하지 않습니다.
print("W2 @ relu(W1 @ v) =", W2 @ relu(W1 @ v))

# %%
# 꺾임이 많으면 모양이 됩니다. 아주 작은 신경망: 입력 1개 -> 은닉 ReLU 단위 3개 -> 출력 1개.
# 은닉 단위는 저마다 다른 자리에서 켜지는 "경첩"입니다.
w_hidden = np.array([1.0, 1.0, 1.0])
b_hidden = np.array([2.0, 0.0, -1.5])     # 경첩의 위치는 x = -2, 0, 1.5
w_out = np.array([1.0, -2.0, 2.0])        # 각 경첩이 출력에 얼마나 반영되는지

for x_value in [-3.0, -2.0, -1.0, 0.0, 1.0, 1.5, 2.0, 3.0]:
    hidden = relu(w_hidden * x_value + b_hidden)
    print(f"x = {x_value:4}   hidden = {hidden}   output = {hidden @ w_out:5.2f}")

# %%
# 여러 x 값에 대해 경첩 세 개와 그 가중합을 한꺼번에 그립니다.
xs = np.linspace(-3, 3, 301)
hidden_all = relu(np.outer(xs, w_hidden) + b_hidden)    # 301행, 단위마다 한 열
output_all = hidden_all @ w_out

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for j in range(3):
    axes[0].plot(xs, w_out[j] * hidden_all[:, j], lw=2, label=f"unit {j + 1} × {w_out[j]:+.0f}")
axes[0].set_title("Three ReLU hinges (times their output weight)")
axes[0].legend()
axes[1].plot(xs, output_all, color="black", lw=2.5)
axes[1].set_title("Their sum: the network's output")
for ax in axes:
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xlabel("input x")
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("relu_pieces.png", dpi=100)  # script-only

# %%
# 해 보기: b_hidden의 숫자 하나를 바꿔 경첩을 옮기거나, 네 번째 단위를 추가해 보세요.
# 해 보기: 그림에서 relu를 step으로 바꿔 보세요. 모양이 어떻게 되나요?
