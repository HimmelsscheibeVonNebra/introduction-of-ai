# 작은 CNN의 saliency map, 그리고 건전성 검사
# 어떤 픽셀 때문에 신경망이 "3"이라고 했을까? 픽셀에 색을 칠하는 고전적인 방법 셋:
#   기울기(gradient)          픽셀이 조금 바뀔 때 점수가 얼마나 바뀌는가
#   기울기 x 입력             기울기에 그 픽셀 자신의 밝기를 곱한 것
#   가림(occlusion)           2x2 조각을 검게 가리면 점수가 얼마나 떨어지는가
# 그다음 Adebayo 등(2018)의 건전성 검사: 가중치가 무작위인 신경망으로 모든 것을
# 되풀이합니다. 지도가 거의 바뀌지 않는다면, 그 지도는 모델이 배운 것이 아니라
# 입력을 보여 주고 있던 것입니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

torch.manual_seed(0)
digits = load_digits()                                   # 손글씨 숫자 1,797개, 8x8 픽셀
X = torch.tensor(digits.images / 16.0, dtype=torch.float32).unsqueeze(1)   # 밝기 0..1, 모양 (N, 1, 8, 8)
y = torch.tensor(digits.target)
tr, te = train_test_split(np.arange(len(y)), test_size=0.3, random_state=0, stratify=digits.target)


# 작은 CNN: 합성곱 층 두 개, 그다음 숫자 10개 중 하나를 고르는 층 하나.
def make_cnn():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 2 * 2, 10),
    )


# 학습 이미지를 40번 훑으며 학습합니다. 한 번에 64장씩.
cnn = make_cnn()
opt = torch.optim.Adam(cnn.parameters(), lr=3e-3)
for epoch in range(40):
    perm = torch.randperm(len(tr))
    for i in range(0, len(perm), 64):
        b = torch.tensor(tr)[perm[i:i + 64]]
        loss = nn.functional.cross_entropy(cnn(X[b]), y[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
with torch.no_grad():
    acc = (cnn(X[te]).argmax(1) == y[te]).float().mean().item()
print(f"test accuracy {acc:.3f}")

# %%
# 지도를 만드는 세 가지 방법. 모두 8x8 배열, 즉 픽셀마다 숫자 하나를 돌려줍니다.
def gradient(model, x, cls):
    x = x.clone().requires_grad_(True)       # 점수가 x에 어떻게 기대는지 추적하라고 PyTorch에 요청
    model(x)[0, cls].backward()              # d(클래스 cls의 점수) / d(각 픽셀)을 계산
    return x.grad[0, 0].abs().numpy()


def grad_times_input(model, x, cls):
    x = x.clone().requires_grad_(True)
    model(x)[0, cls].backward()
    return (x.grad * x)[0, 0].detach().numpy()


def occlusion(model, x, cls, size=2):
    with torch.no_grad():
        base = model(x)[0, cls].item()
        heat = np.zeros((8, 8))
        for i in range(0, 8, size):
            for j in range(0, 8, size):
                z = x.clone()
                z[0, 0, i:i + size, j:j + size] = 0                    # 조각 하나를 검게 가림
                heat[i:i + size, j:j + size] = base - model(z)[0, cls].item()
    return heat


METHODS = {"gradient": gradient, "gradient x input": grad_times_input, "occlusion": occlusion}
idx = int(te[(y[te] == 3).nonzero()[0, 0]])            # 테스트 이미지 중 첫 번째 3
x = X[idx:idx + 1]
with torch.no_grad():
    probs = torch.softmax(cnn(x), dim=1)[0]
print(f"the trained network says '3' with probability {probs[3].item():.3f}")
maps = {name: f(cnn, x, 3) for name, f in METHODS.items()}

# %%
# 건전성 검사: 설계는 같고 가중치는 무작위인 신경망. 숫자에 대해 아무것도 모르니,
# 이 신경망을 정직하게 설명한 지도는 달라 보여야 합니다.
torch.manual_seed(1)
random_cnn = make_cnn()
random_maps = {name: f(random_cnn, x, 3) for name, f in METHODS.items()}


# 순위 상관: 지도마다 픽셀을 순위로 바꾸고(가장 밝은 픽셀 1등, 2등, ...),
# 두 순위가 얼마나 비슷한지 잽니다. +1이면 똑같고, 0이면 관계없음.
def rank_corr(a, b):
    ra, rb = np.argsort(np.argsort(a.ravel())), np.argsort(np.argsort(b.ravel()))
    return float(np.corrcoef(ra, rb)[0, 1])


print("rank correlation between the map of the TRAINED and of a RANDOM network")
print("(high = the map does not depend on what the model learned):")
for name in METHODS:
    print(f"  {name:17} {rank_corr(np.abs(maps[name]), np.abs(random_maps[name])):+.2f}")
print(f"  {'the input itself':17} {rank_corr(np.abs(maps['gradient x input']), x[0, 0].numpy()):+.2f}"
      "  (gradient x input vs. the raw pixels)")

# %%
# 입력과 지도 여섯 장을 그립니다. 윗줄은 학습된 신경망, 아랫줄은 무작위 신경망.
fig, axes = plt.subplots(2, 4, figsize=(9, 4.6))
axes[0, 0].imshow(x[0, 0], cmap="gray_r")
axes[0, 0].set_title("input (a 3)")
axes[1, 0].axis("off")
axes[1, 0].text(0.1, 0.5, "random\nweights", fontsize=12)
for k, name in enumerate(METHODS, start=1):
    axes[0, k].imshow(np.abs(maps[name]), cmap="hot")
    axes[0, k].set_title(name)
    axes[1, k].imshow(np.abs(random_maps[name]), cmap="hot")
for ax in axes.ravel():
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
fig.savefig("saliency.png", dpi=100)  # script-only
print("saved saliency.png")  # script-only
# notebook-only: plt.show()

# %%
# 학습된 신경망에서나 학습되지 않은 신경망에서나 똑같이 그럴듯해 보이는 지도는
# 입력의 그림이지 모델의 설명이 아닙니다. 기울기 x 입력은 여기서 크게 실패합니다.
# 픽셀 값을 곱하기 때문에 기울기가 무엇을 말하든 숫자 모양처럼 보입니다. 가림도
# 높은 점수를 받는데, 일부는 따분한 이유 때문입니다. 빈 조각은 어느 신경망에서도
# 아무것도 바꾸지 않으므로 두 지도가 0을 많이 공유합니다. 모델이 배운 것에 가장
# 많이 기대는 것은 단순한 기울기입니다.
# 해 보기: 가림을 size=1과 size=4로 실행하고, 숫자가 그려진 픽셀에서만 지도를
# 비교해 보세요. 사용자에게 보여 줄 지도로 어느 것을 고르겠습니까?
