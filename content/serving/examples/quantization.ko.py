# 양자화: 가중치를 8비트나 4비트로 저장하기
# 모델의 가중치는 보통 16비트나 32비트 소수로 학습합니다. 이것을 8비트나 4비트 정수로 저장해 서빙하면
# 메모리가 2~8배 줄고, 토큰당 읽어야 하는 바이트가 줄어서 디코딩도 빨라집니다. 대신 반올림 오차가
# 생깁니다. 먼저 손으로 반올림해 보고, 작은 신경망을 양자화해서 오차와 남는 정확도를 잽니다.

# %%
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

torch.manual_seed(0)
torch.set_num_threads(1)

# 손으로: 가중치 다섯 개를 -7에서 +7 사이의 정수로 저장합니다(4비트, 한 비트는 부호).
# 스케일은 가장 큰 가중치를 7로 나눈 값이라서, 가장 큰 가중치가 정확히 7이 됩니다.
weights = np.array([0.10, -0.32, 0.06, 0.70, -0.21])
scale = np.abs(weights).max() / 7
integers = np.round(weights / scale).astype(int)
restored = integers * scale
print("scale:", round(float(scale), 3))
print("stored integers:", integers.tolist())
print("restored weights:", np.round(restored, 3).tolist())
print("rounding error:", np.round(weights - restored, 3).tolist())


# 같은 방법을 행렬 전체에 적용합니다. per_channel이 True이면 행(출력 채널) 하나하나가 자기 스케일을
# 갖고, 아니면 행렬 전체가 스케일 하나를 같이 씁니다. 오차를 재기 위해 되돌려 놓은 값을 돌려줍니다.
def quantize(w, bits, per_channel):
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        scale = w.abs().amax(dim=1, keepdim=True) / qmax
    else:
        scale = w.abs().max() / qmax
    q = torch.clamp(torch.round(w / scale), -qmax, qmax)
    return q * scale


# %%
# 1. 실제 LLM 가중치처럼 아주 큰 "이상치"가 몇 개 섞인 무작위 가중치 행렬에서 오차를 봅니다.
# W[mask] *= 20은 1000개 중 약 1개의 가중치를 20배로 키웁니다.
W = torch.randn(512, 512) * 0.02
W[torch.rand_like(W) < 0.001] *= 20
print("\nrelative error of the weights (||W - Wq|| / ||W||):")
for bits in [8, 4, 2]:
    for pc in [False, True]:
        err = ((W - quantize(W, bits, pc)).norm() / W.norm()).item()
        print(f"  int{bits} {'per-channel' if pc else 'per-tensor ':11}: {err:.3f}")

# %%
# 2. 신경망이 여전히 잘 동작할까요? 8 x 8 숫자 이미지로 작은 분류기를 학습시킨 뒤, 모든 가중치
# 행렬을 양자화하고 다시 시험합니다.
d = load_digits()
X_tr, X_te, y_tr, y_te = train_test_split(torch.tensor(d.data / 16, dtype=torch.float32),
                                          torch.tensor(d.target), test_size=0.3, random_state=0)
net = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
for _ in range(300):
    loss = nn.functional.cross_entropy(net(X_tr), y_tr)
    opt.zero_grad()
    loss.backward()
    opt.step()


# 정확도 = 가장 높은 점수를 받은 숫자가 정답인 시험 이미지의 비율.
def accuracy(model):
    with torch.no_grad():
        return (model(X_te).argmax(1) == y_te).float().mean().item()


print(f"\nfloat32 network: test accuracy {accuracy(net):.3f}")

# 원래 가중치의 복사본을 남겨 둡니다. 비트 수마다 가중치를 양자화한 값으로 덮어쓰고 시험하며,
# 마지막에 원래대로 되돌려 놓습니다.
original = {n: p.detach().clone() for n, p in net.named_parameters() if p.dim() == 2}
for bits in [8, 4, 3, 2]:
    with torch.no_grad():
        for n, p in net.named_parameters():
            if n in original:
                p.copy_(quantize(original[n], bits, per_channel=True))
    print(f"int{bits} weights (per-channel): test accuracy {accuracy(net):.3f}")
with torch.no_grad():
    for n, p in net.named_parameters():
        if n in original:
            p.copy_(original[n])

# %%
# 3. LLM에서는 어떤 뜻일까요? 가중치 메모리 = 매개변수 수 x 가중치 하나의 바이트 수.
print("\nweight memory for a 7-billion-parameter model:")
for name, bits in [("float32", 32), ("bfloat16", 16), ("int8", 8), ("int4", 4)]:
    print(f"  {name:9} {7e9 * bits / 8 / 1e9:5.1f} GB")

# %%
# 이 작은 신경망에서는 채널 단위 8비트, 4비트, 3비트까지도 정확도가 거의 떨어지지 않습니다. 2비트
# (모든 가중치가 스케일의 -1, 0, +1배가 됨)에서는 무너집니다. 큰 모델은 더 민감해서 8비트와
# 4비트가 흔한 선택입니다. 채널 단위 스케일이 중요한 이유는 이상치 하나가 전체의 스케일을 정해
# 버리기 때문입니다. 실제 4비트 방법은 더 잘게 나눈 묶음을 쓰고, 보정용 데이터로 어떤 오차가
# 중요한지 정합니다.
# 해 보기: 2번 부분에서 행렬 단위(per-tensor) 스케일을 써 보세요. 몇 비트에서 정확도가 무너지나요?
