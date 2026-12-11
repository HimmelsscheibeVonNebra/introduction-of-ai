# 의도한 망각: unlearning과 소속 추론 검사
# 누군가 학습된 모델에서 자기 데이터를 지워 달라고 요청합니다. 정확한 답은 그
# 데이터 없이 다시 학습하는 것인데, 큰 모델에서는 비용이 많이 듭니다. 값싼 지름길은
# "경사 상승"입니다. 그 예제들에서 모델이 "더 못하도록" 밀어붙이는 것입니다. 그다음
# 소속 추론 검사가 묻습니다. 모델이 여전히 그 예제들을 본 것처럼 행동하는가?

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


# forgetting.py와 같은 작은 신경망과 학습 반복문.
def make_net(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))


def train(net, Xs, ys, epochs=60, lr=1e-3, seed=0):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for b in torch.randperm(len(ys), generator=g).split(32):
            opt.zero_grad()
            nn.functional.cross_entropy(net(Xs[b]), ys[b]).backward()
            opt.step()
    return net


def acc(net, Xs, ys):
    with torch.no_grad():
        return (net(Xs).argmax(1) == ys).float().mean().item()


# %%
# 잊을 집합: 학습 이미지 40장. 암기가 잘 보이도록 일부러 "틀린" 레이블을
# 붙입니다(한 사람의 특이한 개인 데이터라고 생각하세요).
g = torch.Generator().manual_seed(3)
forget = torch.randperm(len(ytr), generator=g)[:40]
ytr_noisy = ytr.clone()
ytr_noisy[forget] = (ytr[forget] + 1 + torch.randint(0, 9, (40,), generator=g)) % 10
retain = torch.ones(len(ytr), dtype=torch.bool)
retain[forget] = False
print(f"{len(forget)} images to forget, {retain.sum().item()} to keep")
print("first five: true labels", ytr[forget[:5]].tolist(), "-> stored labels", ytr_noisy[forget[:5]].tolist())

# %%
# 소속 추론 검사를 먼저 손으로: 잊을 집합의 예제 2개와 처음 보는 예제 3개, 그리고
# 각각의 손실(손실이 낮으면 그 레이블이 익숙해 보인다는 뜻).
demo_in = torch.tensor([0.1, 0.5])
demo_out = torch.tensor([0.3, 0.8, 1.2])
pairs = (demo_in[:, None] < demo_out[None, :]).float()     # 잊을 예제의 손실이 더 낮은 쌍에 1
print(pairs)
print(f"AUC = {pairs.mean().item():.3f}  (share of pairs where the forget example has the lower loss)")


def losses(net, Xs, ys):
    with torch.no_grad():
        return nn.functional.cross_entropy(net(Xs), ys, reduction="none")


def membership_auc(net):
    # 잊을 집합(저장된 레이블과 함께)을, 무작위로 틀린 레이블을 붙인 처음 보는
    # 테스트 이미지와 비교합니다. 1.0 = 분명히 기억함, 0.5 = 흔적 없음.
    gw = torch.Generator().manual_seed(4)
    fake = (yte + 1 + torch.randint(0, 9, (len(yte),), generator=gw)) % 10
    l_in, l_out = losses(net, Xtr[forget], ytr_noisy[forget]), losses(net, Xte, fake)
    return (l_in[:, None] < l_out[None, :]).float().mean().item()


def describe(name, net):
    fa = acc(net, Xtr[forget], ytr_noisy[forget])
    print(f"{name:28s} test acc {acc(net, Xte, yte):.3f}   recalls forget-set labels {fa:5.1%}   "
          f"membership AUC {membership_auc(net):.2f}")


# %%
# 정확한 답: 잊을 집합을 "넣고" 한 번 학습하고(원래 모델), 잊을 집합을 "빼고"
# 처음부터 다시 학습합니다.
original = train(make_net(), Xtr, ytr_noisy, epochs=200)
describe("original (saw forget set)", original)
retrained = train(make_net(), Xtr[retain], ytr_noisy[retain], epochs=200)
describe("retrained without it", retrained)

# %%
# 지름길: 원래 모델에서 출발해, 잊을 집합에 대해 경사 "상승"을 몇 단계 밟습니다.
# 손실을 "더 크게" 만드는 단계입니다.
for steps in [10, 20, 30, 60]:
    net = make_net()
    net.load_state_dict(original.state_dict())
    opt = torch.optim.SGD(net.parameters(), lr=0.01)
    for _ in range(steps):
        opt.zero_grad()
        (-nn.functional.cross_entropy(net(Xtr[forget]), ytr_noisy[forget])).backward()
        opt.step()
    describe(f"gradient ascent, {steps} steps", net)

# %%
# 데이터 없이 다시 학습하는 것이 기준이 되는 답입니다. 흔적이 남지 않고(소속 추론
# AUC가 0.5 근처) 정확도도 그대로입니다. 경사 상승은 훨씬 싸지만 아무 보장이
# 없습니다. 몇 단계만 밟으면 흔적이 분명히 남고, 소속 추론 검사가 더 이상 구별하지
# 못할 무렵에는 모델 자체가 망가져 있습니다. "잊은 것처럼 보인다"는 "잊었음이
# 증명되었다"와 다릅니다.
# 해 보기: 경사 상승 단계마다 남길 예제 몇 개로 정상 학습 단계도 함께 밟아 보세요
# (흔히 쓰는 보완책). 테스트 정확도가 유지되나요?
