# PyTorch CNN과 일반 신경망 비교
# 작은 합성곱 신경망(CNN)과 완전 연결 신경망(MLP)을 비슷한 크기로 만들어 8x8
# 숫자 그림으로 학습합니다. 둘 다 제자리에 있는 숫자는 잘 맞힙니다. 그다음 시험용
# 숫자를 전부 딱 한 픽셀만 옮겨 봅니다. 어디서나 같은 작은 필터를 쓰는 CNN이
# 훨씬 잘 버팁니다.

# %%
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

torch.manual_seed(0)                                   # 실행할 때마다 같은 무작위 출발점
digits = load_digits()
# PyTorch는 텐서(NumPy 배열과 비슷한 것)로 계산합니다. 모양: (이미지, 채널, 행, 열).
X = torch.tensor(digits.images / 16.0, dtype=torch.float32).unsqueeze(1)
y = torch.tensor(digits.target)
idx_train, idx_test = train_test_split(np.arange(len(y)), test_size=0.3, random_state=0, stratify=digits.target)
X_train, X_test, y_train, y_test = X[idx_train], X[idx_test], y[idx_train], y[idx_test]
print("training images:", tuple(X_train.shape), " test images:", tuple(X_test.shape))

# %%
# CNN: 합성곱 -> ReLU -> 풀링 블록 두 개, 그다음 평범한 층 하나.
cnn = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(),     # 3x3 필터 16개
    nn.MaxPool2d(2),                                           # 8x8 -> 4x4
    nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(),    # 16x3x3 필터 32개
    nn.MaxPool2d(2),                                           # 4x4 -> 2x2
    nn.Flatten(), nn.Linear(32 * 2 * 2, 10),                   # 숫자 128개 -> 점수 10개
)
# MLP: 픽셀 64개를 한 줄로 펴서 완전 연결 층 두 개를 씁니다.
mlp = nn.Sequential(nn.Flatten(), nn.Linear(64, 96), nn.ReLU(), nn.Linear(96, 10))

# 이미지 한 장을 CNN에 통과시키며 층마다 모양을 출력합니다.
h = X_train[:1]
print("input", tuple(h.shape))
for layer in cnn:
    h = layer(h)
    print(f"  after {layer.__class__.__name__:9} {tuple(h.shape)}")

for name, model in [("CNN", cnn), ("MLP", mlp)]:
    print(f"{name}: {sum(p.numel() for p in model.parameters()):,} parameters")


# %%
# 학습: 이미지를 64장씩 묶어 보여 주고, 손실을 재고,
# loss.backward()가 모든 기울기를 계산하게 하고, Adam이 한 걸음 움직이게 합니다.
def train(model, epochs=40):
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        perm = torch.randperm(len(X_train))               # 에폭마다 새로 섞은 순서
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            opt.zero_grad()
            loss = loss_fn(model(X_train[b]), y_train[b])
            loss.backward()
            opt.step()
    return model


# 정확도: 가장 높은 점수가 정답 숫자인 이미지의 비율.
def accuracy(model, X, y):
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()


# 모든 이미지를 오른쪽으로 dx, 아래로 dy 픽셀 옮깁니다. 비는 가장자리는 빈칸으로 둡니다.
def shift(X, dx, dy):
    out = torch.zeros_like(X)
    H, W = X.shape[2:]
    out[:, :, max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = \
        X[:, :, max(-dy, 0):H + min(-dy, 0), max(-dx, 0):W + min(-dx, 0)]
    return out


# %%
for name, model in [("CNN", cnn), ("MLP", mlp)]:
    train(model)
    moves = [(1, 0), (-1, 0), (0, 1), (0, -1)]            # 오른쪽, 왼쪽, 아래, 위
    shifted = [accuracy(model, shift(X_test, dx, dy), y_test) for dx, dy in moves]
    print(f"{name}: test accuracy {accuracy(model, X_test, y_test):.3f}   "
          f"moved by 1 pixel: {np.mean(shifted):.3f} on average")

# %%
# 첫 번째 층은 무엇을 배웠을까요? 처음 필터 4개의 3x3 가중치를 봅니다.
w = cnn[0].weight.detach().numpy()[:4, 0]
for k in range(4):
    print(f"filter {k}:\n{w[k].round(2)}")

# %%
# 해 보기: 두 신경망을 무작위로 옮긴 학습 이미지 복사본으로도 학습시키고
# (데이터 증강) 옮긴 숫자를 다시 시험해 보세요. 누가 더 좋아지나요?
