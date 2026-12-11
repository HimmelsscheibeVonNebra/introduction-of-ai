# 손으로 해 보는 순환 신경망: 기억, 펼치기, 기울기 소실
# 순환 신경망(RNN)은 숫자를 하나씩 읽으면서 은닉 상태라는 작은 기억을 간직합니다.
# 한 단계를 연필로 계산해 보고, 짧은 순서열에 돌려 기억이 흐려지는 것을 보고,
# 기울기가 얼마나 줄어드는지 재 봅니다.

# %%
import numpy as np

# 입력 숫자 1개와 기억 숫자 2개(은닉 상태)를 가진 아주 작은 RNN의 가중치.
W_xh = np.array([[0.5],
                 [-0.3]])          # 입력이 각 기억 숫자에 들어가는 정도
W_hh = np.array([[0.4, 0.1],
                 [-0.2, 0.6]])     # 이전 기억이 새 기억에 들어가는 정도
b = np.zeros(2)                    # 기억 숫자마다 더하는 상수


# RNN 한 단계: 새 기억 = tanh(W_xh * x + W_hh * 이전 기억 + b).
def rnn_step(x, h):
    return np.tanh(W_xh @ x + W_hh @ h + b)


# %%
# 한 단계를 손으로. 기억은 비어 있고(모두 0) 입력은 1.0입니다.
x = np.array([1.0])
h_old = np.array([0.0, 0.0])
# 기억 숫자 하나마다 세 가지 기여를 더한 다음 tanh로 눌러 줍니다.
total_0 = W_xh[0, 0] * x[0] + W_hh[0, 0] * h_old[0] + W_hh[0, 1] * h_old[1] + b[0]
total_1 = W_xh[1, 0] * x[0] + W_hh[1, 0] * h_old[0] + W_hh[1, 1] * h_old[1] + b[1]
print("before tanh:", total_0, total_1)
print("by hand    :", np.tanh(total_0).round(4), np.tanh(total_1).round(4))
print("rnn_step   :", rnn_step(x, h_old).round(4))

# %%
# 순서열 위에서 RNN을 돌립니다. 입력은 첫 단계에서 1이고 그 뒤로는 0입니다.
# 사건이 한 번 있고 그다음은 조용합니다. 모든 단계에서 같은 가중치를 씁니다.
sequence = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
h = np.zeros(2)
for t, value in enumerate(sequence):
    h = rnn_step(np.array([value]), h)
    print(f"step {t}: input {value}  memory {h.round(4)}")

# %%
# 기억이 첫 입력을 기억할까요? 첫 숫자(+1 또는 -1)만 다른 순서열 두 개를 돌리고,
# 두 기억이 얼마나 떨어져 있는지 출력합니다.
for first in (+1.0, -1.0):
    seq = [first] + [0.0] * 7
    h = np.zeros(2)
    for value in seq:
        h = rnn_step(np.array([value]), h)
    print(f"first input {first:+}: memory after 8 steps {h.round(5)}")
h_plus, h_minus = np.zeros(2), np.zeros(2)
print("gap between the two memories after each step:")
for t in range(8):
    value = 0.0 if t > 0 else 1.0
    h_plus = rnn_step(np.array([value]), h_plus)
    h_minus = rnn_step(np.array([-value]), h_minus)
    print(f"  step {t}: {np.abs(h_plus - h_minus).max():.5f}")

# %%
# 작은 규모의 시간에 따른 역전파(BPTT): 기억 숫자 하나와 가중치 w 하나.
# h_t = tanh(w * h_(t-1)). 맨 처음 기억 h_0을 살짝 밀면 마지막 기억이
# 얼마나 바뀔까요? 연쇄 법칙에 따라 단계마다 w * (1 - h_t^2)를 하나씩
# 곱합니다(tanh의 기울기입니다).
def run(w, h0, steps):
    hs = [h0]
    for _ in range(steps):
        hs.append(np.tanh(w * hs[-1]))
    return hs


for w in (0.5, 1.0, 1.5):
    steps = 10
    hs = run(w, 0.5, steps)
    gradient = 1.0
    for t in range(1, steps + 1):
        gradient *= w * (1 - hs[t] ** 2)          # 단계마다 인수 하나
    nudge = 1e-6
    measured = (run(w, 0.5 + nudge, steps)[-1] - hs[-1]) / nudge
    print(f"w = {w}: chain rule {gradient:.5f}   measured by nudging h_0: {measured:.5f}")

# %%
# 1보다 작은 수를 많이 곱하면 아주 빠르게 줄어듭니다.
for factor in (0.9, 0.5, 0.1):
    print(f"factor {factor} per step -> after 10 steps {factor ** 10:.2e}, after 50 steps {factor ** 50:.2e}")

# %%
# 해 보기: 가중치를 정의한 바로 뒤에 W_hh = 2 * W_hh 줄을 넣고 다시 실행해 보세요.
# 두 기억의 차이가 여전히 줄어드나요? 그다음 W_hh = 0 * W_hh를 해 보세요.
# 이전 기억이 새 기억과 이어져 있지 않으면 신경망은 무엇을 기억하나요?
