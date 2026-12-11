# 순전파를 한 단계씩
# 숫자가 아주 작은 신경망을 흘러갑니다: 입력 2개 -> 은닉 단위 3개(ReLU) ->
# 출력 점수 2개 -> softmax 확률. 먼저 반복문으로 손계산하듯 구하고,
# 그다음 층마다 NumPy 한 줄로 구해서 둘이 같은지 확인합니다.

# %%
import numpy as np


def relu(z):
    return np.maximum(0, z)


x = np.array([1.0, 2.0])                  # 입력: 숫자 두 개
W1 = np.array([[0.5, -1.0, 0.3],          # 입력 1에서 은닉 단위 3개로 가는 가중치
               [0.2, 0.4, 0.6]])          # 입력 2에서 은닉 단위 3개로 가는 가중치
b1 = np.array([0.1, 0.0, 0.2])            # 은닉 단위마다 편향 하나
W2 = np.array([[1.0, -1.0],               # 은닉 단위 1 -> 출력 점수 2개
               [0.5, 0.8],                # 은닉 단위 2 -> 출력 점수 2개
               [-0.4, 0.3]])              # 은닉 단위 3 -> 출력 점수 2개
b2 = np.array([0.0, 0.1])

# %%
# 1층 손계산: 은닉 단위는 모두 계단 대신 ReLU를 쓰는 퍼셉트론입니다.
h = []
for j in range(3):
    z = x[0] * W1[0, j] + x[1] * W1[1, j] + b1[j]
    h.append(max(0.0, z))
    print(f"hidden {j + 1}: {x[0]}*{W1[0, j]} + {x[1]}*{W1[1, j]} + {b1[j]} = {z:5.2f}  -> ReLU -> {max(0.0, z):.2f}")

# %%
# 같은 층을 NumPy로: 행렬 곱셈 한 번이 단위 세 개를 모두 계산합니다.
h_numpy = relu(x @ W1 + b1)
print("hidden by hand :", np.round(h, 2))
print("hidden by NumPy:", h_numpy.round(2))

# 2층: 클래스마다 점수 하나
scores = h_numpy @ W2 + b2
print("scores:", scores.round(2))

# %%
# softmax 손계산: exp로 모든 점수를 양수로 만든 다음 합계로 나눕니다.
exps = np.exp(scores)
print("exp(scores):", exps.round(3), "  total:", round(float(exps.sum()), 3))
probs = exps / exps.sum()
print("probabilities:", probs.round(3), "  sum:", round(float(probs.sum()), 3))


def softmax(s):
    s = s - s.max()       # 가장 큰 점수를 빼도 결과는 바뀌지 않지만 ...
    e = np.exp(s)
    return e / e.sum()


# ... 점수가 클 때 exp()가 너무 커져 넘치는 것을 막아 줍니다.
big = np.array([1000.0, 999.0])
with np.errstate(over="ignore", invalid="ignore"):
    print("naive softmax of [1000, 999]:", np.exp(big) / np.exp(big).sum())
print("safe softmax of [1000, 999]: ", softmax(big).round(3))

# %%
# 실제 크기의 신경망: 손글씨 숫자 8x8 그림(픽셀 64개) ->
# 은닉 단위 50개 -> 점수 10개(숫자마다 하나). 가중치는 무작위 숫자라서
# 신경망은 아직 아무것도 배우지 않았습니다.
from sklearn.datasets import load_digits

digits = load_digits()
images = digits.data / 16.0               # 그림 1,797장, 픽셀 값은 0에서 1까지
# 너무 크지도 작지도 않은 무작위 가중치입니다 (이 방법을 He 초기화라고 부르며,
# 뒤의 장에서 설명합니다). default_rng(0)은 "무작위" 숫자가 실행할 때마다 같게 만듭니다.
rng = np.random.default_rng(0)
W_hidden = rng.normal(0, np.sqrt(2 / 64), (64, 50))
b_hidden = np.zeros(50)
W_out = rng.normal(0, np.sqrt(2 / 50), (50, 10))
b_out = np.zeros(10)
print("weights and biases to learn:", W_hidden.size + b_hidden.size + W_out.size + b_out.size)

p = softmax(relu(images[0] @ W_hidden + b_hidden) @ W_out + b_out)
print("first picture shows the digit", digits.target[0])
print("probabilities for 0..9:", p.round(2))

# 모든 그림에 대한 신경망의 추측: 점수가 가장 높은 숫자
all_scores = relu(images @ W_hidden + b_hidden) @ W_out + b_out
guesses = all_scores.argmax(axis=1)
print(f"accuracy before any learning: {np.mean(guesses == digits.target):.3f}   (blind guessing: 0.100)")

# %%
# 해 보기: b1을 바꿔서 은닉 단위 2가 켜지게 해 보세요. 확률이 어떻게 바뀌나요?
# 해 보기: 숫자 신경망의 은닉 단위를 200개로 늘려 보세요. 가중치는 이제 몇 개일까요?
