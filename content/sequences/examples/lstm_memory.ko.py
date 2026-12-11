# RNN 대 LSTM: 게이트, 덧셈으로 이어지는 기억, 그리고 기울기가 얼마나 멀리 닿는가
# 1부는 LSTM 한 단계를 손으로 계산하고 PyTorch와 맞춰 봅니다. 2부는 1에 가까운
# 망각 게이트가 숫자 하나를 여러 단계 동안 지켜 주는 모습을 보여 줍니다. 3부는
# 기울기 소실을 직접 잽니다. 첫 입력을 살짝 밀면 마지막 출력이 얼마나 바뀔까요?
# 기본 RNN과 LSTM에서 각각 알아봅니다.

# %%
import numpy as np
import torch
from torch import nn


# 시그모이드는 어떤 숫자든 0에서 1 사이로 눌러 줍니다. 이것을 "게이트"로 씁니다.
# 0은 닫힘(아무것도 통과 못 함), 1은 열림(전부 통과)입니다.
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# %%
# 1부: LSTM 한 단계를 손으로. 입력 1개, 기억 숫자 2개인 PyTorch LSTMCell은
# 가중치를 2행짜리 블록 네 개로 나누어 가지고 있습니다. 순서는
# 입력 게이트(i), 망각 게이트(f), 새 아이디어(g), 출력 게이트(o)입니다.
torch.manual_seed(0)
cell = nn.LSTMCell(1, 2)
W_x = cell.weight_ih.detach().numpy()       # 입력 -> 4개 블록, 모양 (8, 1)
W_h = cell.weight_hh.detach().numpy()       # 이전 은닉 상태 -> 4개 블록, 모양 (8, 2)
bias = (cell.bias_ih + cell.bias_hh).detach().numpy()

x = np.array([1.0])                         # 입력
h_old = np.array([0.5, -0.5])               # 이전 은닉 상태
c_old = np.array([1.0, 2.0])                # 이전 셀 상태(장기 기억)

raw = W_x @ x + W_h @ h_old + bias          # 숫자 8개: 2개짜리 블록 4개
i_gate = sigmoid(raw[0:2])                  # 새 정보를 얼마나 쓸지
f_gate = sigmoid(raw[2:4])                  # 옛 기억을 얼마나 남길지
g_new = np.tanh(raw[4:6])                   # 새 정보 자체
o_gate = sigmoid(raw[6:8])                  # 기억을 얼마나 출력으로 보여 줄지
c_new = f_gate * c_old + i_gate * g_new     # 옛것은 일부 남기고 새것은 일부 더합니다
h_new = o_gate * np.tanh(c_new)             # 출력은 기억을 걸러서 본 모습입니다
print("forget gate f:", f_gate.round(3), "  input gate i:", i_gate.round(3))
print("new cell state c:", c_new.round(4))
print("new hidden state h:", h_new.round(4))

h_start = torch.tensor(h_old[None, :], dtype=torch.float32)
c_start = torch.tensor(c_old[None, :], dtype=torch.float32)
h_torch, c_torch = cell(torch.tensor([[1.0]]), (h_start, c_start))
print("PyTorch h:", h_torch.detach().numpy().round(4)[0], " c:", c_torch.detach().numpy().round(4)[0])

# %%
# 2부: 게이트가 왜 도움이 될까요? 망각 게이트가 거의 1이고 입력 게이트가 거의 0이라고
# 해 봅시다("가진 것을 지키고 새로 쓰지 마라"). 그러면 셀 상태는 f를 곱하고 더하기만
# 하므로 시간을 지나도 거의 변하지 않습니다. 단계마다 tanh로 눌리는
# 기본 RNN의 기억과 비교해 보세요.
c = 1.0                  # 기억하고 싶은 값
h_rnn = 0.9              # 기본 RNN의 기억에 들어 있는 같은 값
f, i = 0.99, 0.01        # 망각 게이트는 거의 열림, 입력 게이트는 거의 닫힘
for step in range(1, 51):
    c = f * c + i * 0.0                 # LSTM: 99%를 남기고 더하는 것은 없음
    h_rnn = np.tanh(0.5 * h_rnn)        # 가중치 0.5에 입력이 없는 기본 RNN
    if step in (1, 10, 25, 50):
        print(f"after {step:2d} steps: LSTM cell {c:.3f}   plain RNN memory {h_rnn:.1e}")


# %%
# 3부: 기울기 소실을 직접 재 봅니다. 기억 숫자가 32개인 RNN이나 LSTM을 만듭니다.
# LSTM은 망각 게이트의 편향을 1로 시작해서 게이트가 처음에는 대체로 열려
# 있게 합니다(흔히 쓰는 요령). 학습은 전혀 하지 않고 신경망의 구조만
# 살펴봅니다.
def make(cell_type):
    layer = cell_type(input_size=1, hidden_size=32, batch_first=True)
    if cell_type is nn.LSTM:
        for name, p in layer.named_parameters():
            if "bias_hh" in name:
                with torch.no_grad():
                    p[32:64].fill_(1.0)         # 편향에서 망각 게이트 블록
    return layer


# d(마지막 출력) / d(첫 입력)은 얼마나 클까요? 무작위 신경망 20개의 평균을 구합니다.
def gradient_to_first_input(cell_type, length, trials=20):
    sizes = []
    for seed in range(trials):
        torch.manual_seed(seed)
        layer = make(cell_type)
        x = torch.randn(1, length, 1, requires_grad=True)
        out, _ = layer(x)
        out[0, -1].sum().backward()                     # 기울기가 입력까지 거슬러 흐릅니다
        sizes.append(x.grad[0, 0, 0].abs().item())      # 첫 입력에서의 기울기
    return float(np.mean(sizes))


print("size of d(last output)/d(first input), averaged over 20 random networks")
print(f"{'length':>7} {'RNN':>10} {'LSTM':>10}")
for length in [5, 10, 20, 50, 100]:
    rnn_size = gradient_to_first_input(nn.RNN, length)
    lstm_size = gradient_to_first_input(nn.LSTM, length)
    print(f"{length:>7} {rnn_size:10.1e} {lstm_size:10.1e}")

# %%
# 표 읽기: 50단계 뒤에 RNN의 신호는 LSTM의 신호보다 약 백만 배 약합니다.
# 둘 다 크지 않으므로 LSTM도 아주 긴 문맥에서는 어려움을 겪고, 그래서 어텐션이
# 모든 위치를 직접 연결합니다.
# 해 보기: 망각 게이트 줄(p[32:64].fill_(1.0) 줄)을 지우고 다시 실행해 보세요.
# 길이 50과 100에서 LSTM의 숫자는 어떻게 달라지나요?
