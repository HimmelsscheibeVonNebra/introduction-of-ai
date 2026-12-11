# 우연한 망각: 치명적 망각과 재연
# 신경망이 과제 A(숫자 0-4)를 배운 다음 과제 B(숫자 5-9)를 배웁니다. B만으로
# 학습하면 A를 거의 완전히 잊어버립니다. 이것이 "치명적 망각"입니다. 저장해 둔
# A의 예제 몇 개를 B 학습에 섞으면("재연") A를 상당히 되찾습니다.

# %%
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(0)
digits = load_digits()
X = torch.tensor(digits.data / 16.0, dtype=torch.float32)     # 이미지마다 픽셀 밝기 64개, 0..1
y = torch.tensor(digits.target)
idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.5, random_state=0, stratify=digits.target)
Xtr, ytr, Xte, yte = X[idx_tr], y[idx_tr], X[idx_te], y[idx_te]


# 작은 신경망: 픽셀 64개를 받아, 은닉 유닛 128개를 거쳐, 숫자 점수 10개를 냅니다.
def make_net(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))


# Adam으로, 이미지 32장씩 묶은 미니배치로, 정해진 에포크만큼 학습합니다.
def train(net, Xs, ys, epochs=60, lr=1e-3, seed=0):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for b in torch.randperm(len(ys), generator=g).split(32):
            opt.zero_grad()
            nn.functional.cross_entropy(net(Xs[b]), ys[b]).backward()
            opt.step()
    return net


# 정확도: 가장 높은 점수가 올바른 숫자인 이미지의 비율.
def acc(net, Xs, ys):
    with torch.no_grad():
        return (net(Xs).argmax(1) == ys).float().mean().item()


# %%
# 과제 A: 숫자 0-4.  과제 B: 숫자 5-9.
A_tr, B_tr = ytr < 5, ytr >= 5
A_te, B_te = yte < 5, yte >= 5
print(f"task A: {A_tr.sum().item()} training images, task B: {B_tr.sum().item()} training images")

net = train(make_net(), Xtr[A_tr], ytr[A_tr])
print(f"after task A:              A {acc(net, Xte[A_te], yte[A_te]):.3f}")
train(net, Xtr[B_tr], ytr[B_tr], seed=1)
print(f"after task B (no replay):  A {acc(net, Xte[A_te], yte[A_te]):.3f}   B {acc(net, Xte[B_te], yte[B_te]):.3f}")

# %%
# 재연: 과제 A의 학습 이미지 중 일부를 남겨 두었다가 과제 B 학습에 섞습니다.
# 매번 새 신경망에서 다시 시작합니다.
for share in [0.02, 0.05, 0.20]:
    net = train(make_net(), Xtr[A_tr], ytr[A_tr])
    g = torch.Generator().manual_seed(2)
    a_idx = torch.nonzero(A_tr).flatten()
    keep = a_idx[torch.randperm(len(a_idx), generator=g)[: int(share * len(a_idx))]]
    mix = torch.cat([torch.nonzero(B_tr).flatten(), keep])
    train(net, Xtr[mix], ytr[mix], seed=1)
    print(f"after task B, replay {len(keep):3d} old examples ({share:.0%}): "
          f"A {acc(net, Xte[A_te], yte[A_te]):.3f}   B {acc(net, Xte[B_te], yte[B_te]):.3f}")

# %%
# B만으로 학습하면 모든 가중치가 B 쪽으로 끌려가고, A를 붙잡아 두는 것이 아무것도
# 없습니다. 재연한 A의 예제 몇 개가 B를 배우는 동안 신경망에게 A를 계속 일깨워
# 줍니다. 다른 대책: A에 중요한 가중치가 바뀌는 것에 벌점을 주거나, 과제마다 작은
# 부속품(어댑터)을 따로 두기.
# 해 보기: 과제 A를 50% 재연해 보세요. A가 완전히 돌아오나요? B는 무엇을 잃나요?
