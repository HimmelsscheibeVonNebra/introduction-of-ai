# 유명한 CNN의 두 가지 아이디어: 작은 필터(VGG)와 건너뛰기 연결(ResNet)
# 1부는 가중치를 셉니다. 3x3 필터 두 겹은 5x5 필터 하나만큼 넓게 보지만
# 가중치는 더 적게 씁니다. 2부는 건너뛰기 연결(x + F(x))이 있을 때와 없을 때,
# 깊은 층 더미를 기울기가 얼마나 멀리 거슬러 갈 수 있는지 잽니다.

# %%
import numpy as np
import torch
from torch import nn

# 1부: 입력과 출력이 C채널일 때 5x5 합성곱 층 하나와 3x3 층 두 개의 가중치.
# 필터 하나에는 k * k * C개의 가중치가 있고 필터는 C개입니다. 편향은 무시합니다.
C = 32
one_5x5 = 5 * 5 * C * C
two_3x3 = 2 * (3 * 3 * C * C)
print(f"one 5x5 layer : {one_5x5:,} weights")
print(f"two 3x3 layers: {two_3x3:,} weights  ({two_3x3 / one_5x5:.0%} of the 5x5 layer)")

# PyTorch로 개수를 확인합니다.
layer_5x5 = nn.Conv2d(C, C, kernel_size=5, bias=False)
layers_3x3 = nn.Sequential(nn.Conv2d(C, C, kernel_size=3, bias=False), nn.Conv2d(C, C, kernel_size=3, bias=False))
print("PyTorch says:", sum(p.numel() for p in layer_5x5.parameters()), "and",
      sum(p.numel() for p in layers_3x3.parameters()))

# %%
# 두 버전의 출력 픽셀 하나는 그림의 얼마만큼을 "볼까요"? 9x9 그림을 넣고
# 가운데 출력 픽셀이 의존하는 입력 픽셀(기울기가 0이 아닌 픽셀)의
# 개수를 셉니다.
def pixels_seen(model, channels):
    x = torch.randn(1, channels, 9, 9, requires_grad=True)
    out = model(x)
    middle = out.shape[-1] // 2
    out[0, 0, middle, middle].backward()
    return int((x.grad[0].abs().sum(dim=0) > 0).sum())


print("input pixels seen by one output pixel:")
print("  one 5x5 layer :", pixels_seen(nn.Conv2d(1, 1, 5), 1))
print("  two 3x3 layers:", pixels_seen(nn.Sequential(nn.Conv2d(1, 1, 3), nn.Conv2d(1, 1, 3)), 1))
print("  (both see a 5 x 5 = 25 pixel square)")


# %%
# 2부: 숫자 16개짜리 층을 깊게 쌓은 것. 기본형과 건너뛰기 연결이 있는 형.
# 기본 층:    x -> tanh(W x)
# 잔차 층:    x -> x + tanh(W x)    (층의 입력을 출력에 더합니다)
class Stack(nn.Module):
    def __init__(self, depth, residual):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(16, 16) for _ in range(depth)])
        self.residual = residual

    def forward(self, x):
        for layer in self.layers:
            if self.residual:
                x = x + torch.tanh(layer(x))
            else:
                x = torch.tanh(layer(x))
        return x


# 입력이 바뀌면 출력이 얼마나 강하게 반응할까요? 무작위 신경망 20개의 평균입니다.
def gradient_size(depth, residual, trials=20):
    sizes = []
    for seed in range(trials):
        torch.manual_seed(seed)
        net = Stack(depth, residual)
        x = torch.randn(1, 16, requires_grad=True)
        net(x).sum().backward()
        sizes.append(x.grad.abs().mean().item())
    return float(np.mean(sizes))


print("size of d(output)/d(input), averaged over 20 random networks")
print(f"{'layers':>7} {'plain':>10} {'with skip':>10}")
for depth in [2, 10, 30, 60]:
    print(f"{depth:>7} {gradient_size(depth, False):10.1e} {gradient_size(depth, True):10.1e}")

# %%
# 표 읽기: 건너뛰기가 없으면 기울기가 층마다 줄어듭니다(RNN의 기울기
# 소실과 같습니다). x + F(x)에는 입력까지 "더하기 1"로 곧장 가는 직통
# 길이 있어 기울기가 사라지지 않고 오히려 조금 커집니다.
# (실제 ResNet은 정규화 층으로 이를 다스립니다.)
# 해 보기: `x + torch.tanh(layer(x))`를 `x + 0.1 * torch.tanh(layer(x))`(더 약한 가지)로
# 바꿔 보세요. 60층의 숫자는 어떻게 달라지나요? 그다음 폭을 16 대신 64로 해 보세요.
