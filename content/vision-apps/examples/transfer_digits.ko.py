# 숫자로 해 보는 전이 학습: 옮긴 그림으로 0-4를 배우고, 그것을 5-9에 다시 쓰기
# 1단계: 숫자 0-4 그림을 많이 써서 작은 CNN을 학습합니다. 그림을 최대 한 픽셀까지
# 무작위로 옮겨서, 필터가 그런 변화에 익숙해지게 합니다.
# 2단계: 이제 5-9를 알아봐야 하는데, 각 숫자마다 이름표가 붙은 그림이 몇 장뿐이고
# 모두 가운데에 반듯하게 놓여 있습니다. 네 가지 방법을 비교합니다. 처음부터 새로 학습한
# 필터, 학습하지 않는 무작위 필터(대조군), 새 마지막 층만 학습하고 옛 필터는 고정한
# 방법, 옛 필터를 살살 미세 조정하는 방법입니다.
# 가운데 그림과 가운데에서 벗어난 그림 두 가지로 시험하고, 이름표 붙은 몇 장을 뽑는
# 무작위 선택을 여러 번 해서 평균을 냅니다.

# %%
import copy

import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

digits = load_digits()
X = torch.tensor(digits.images / 16.0, dtype=torch.float32).unsqueeze(1)   # (그림 수, 1, 8, 8)
y = torch.tensor(digits.target)
idx_train, idx_test = train_test_split(np.arange(len(y)), test_size=0.3, random_state=0, stratify=digits.target)

# 옛 과제는 숫자 0-4, 새 과제는 5-9입니다. 5-9를 0-4로 이름을 바꿔서
# 출력이 5개인 층이 둘 다에 맞게 합니다.
old_train = [i for i in idx_train if y[i] < 5]
old_test = [i for i in idx_test if y[i] < 5]
new_pool = [i for i in idx_train if y[i] >= 5]       # 이 중에서 몇 장만 이름표를 붙일 수 있습니다
new_test = [i for i in idx_test if y[i] >= 5]
print(f"old task (0-4): {len(old_train)} training pictures")
print(f"new task (5-9): we will label only a few of {len(new_pool)}; {len(new_test)} pictures to test")


# %%
# 모든 그림을 오른쪽으로 dx, 아래로 dy 픽셀 옮깁니다. 비는 가장자리는 빈칸으로 둡니다.
def shift(images, dx, dy):
    out = torch.zeros_like(images)
    H, W = images.shape[2:]
    out[:, :, max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = \
        images[:, :, max(-dy, 0):H + min(-dy, 0), max(-dx, 0):W + min(-dx, 0)]
    return out


# 그림마다 가로와 세로로 -1, 0, +1 픽셀 중 무작위로 하나씩 옮깁니다.
def random_shift(images):
    out = torch.empty_like(images)
    dx = torch.randint(-1, 2, (len(images),))
    dy = torch.randint(-1, 2, (len(images),))
    for sx in (-1, 0, 1):
        for sy in (-1, 0, 1):
            chosen = (dx == sx) & (dy == sy)           # 이 이동을 받을 그림은 True
            if chosen.any():
                out[chosen] = shift(images[chosen], sx, sy)
    return out


# "특징" 부분: 그림을 숫자 128개로 바꾸는 합성곱 층들.
def make_features():
    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
    )


# 주어진 매개변수만 Adam으로 학습합니다. moved=True이면 묶음마다 무작위로
# 먼저 옮깁니다(데이터 증강).
def train(model, params, Xs, ys, steps, lr, moved=False):
    opt = torch.optim.Adam(params, lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for step in range(steps):
        b = torch.randint(0, len(Xs), (min(64, len(Xs)),))   # 무작위 묶음
        batch = random_shift(Xs[b]) if moved else Xs[b]
        opt.zero_grad()
        loss_fn(model(batch), ys[b]).backward()
        opt.step()


# 정확도: 가장 높은 점수가 정답인 그림의 비율.
def accuracy(model, Xs, ys):
    with torch.no_grad():
        return (model(Xs).argmax(1) == ys).float().mean().item()


# %%
# 1단계: 무작위로 옮긴 그림 630장으로 옛 과제(숫자 0-4)를 배웁니다.
torch.manual_seed(0)
features = make_features()
old_model = nn.Sequential(features, nn.Linear(128, 5))
train(old_model, old_model.parameters(), X[old_train], y[old_train], steps=800, lr=3e-3, moved=True)
print(f"old task, test accuracy: {accuracy(old_model, X[old_test], y[old_test]):.3f}")

# %%
# 2단계: 새 과제를 위한 네 가지 방법. 모두 새 마지막 층을 가집니다.
def new_model(plan):
    if plan in ("from scratch", "random filters, frozen"):
        feats = make_features()                       # 새로 만든 무작위 필터
    else:
        feats = copy.deepcopy(features)               # 0-4에서 배운 필터
    model = nn.Sequential(feats, nn.Linear(128, 5))   # 마지막 층은 항상 새것
    if plan in ("random filters, frozen", "pretrained, frozen"):
        for p in feats.parameters():
            p.requires_grad = False                   # 고정: 이 숫자들은 바뀌지 않습니다
    return model


plans = ["from scratch", "random filters, frozen", "pretrained, frozen", "pretrained, fine-tuned"]
lrs = {"from scratch": 3e-3, "random filters, frozen": 3e-3, "pretrained, frozen": 3e-3, "pretrained, fine-tuned": 1e-3}
for plan in plans:
    m = new_model(plan)
    trained = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"{plan:>24}: trains {trained:,} of {sum(p.numel() for p in m.parameters()):,} numbers")

# %%
# 새 과제의 시험 묶음 두 개: 가운데 그림, 그리고 같은 그림을 무작위로 옮긴 것.
Xn_centred, yn = X[new_test], y[new_test] - 5
torch.manual_seed(123)
Xn_moved = random_shift(Xn_centred)

ks = [1, 2, 5, 10]                                    # 숫자마다 이름표 붙은 그림 수
draws = 6                                             # 이름표 붙은 그림을 무작위로 고르는 횟수
rng = np.random.default_rng(0)
results = {test: {plan: [] for plan in plans} for test in ("centred", "off-centre")}
for k in ks:
    scores = {test: {plan: [] for plan in plans} for test in results}
    for draw in range(draws):
        # 숫자 5-9마다 이름표 붙은 그림 k장을 무작위로 뽑습니다(리스트 컴프리헨션)
        pick = [i for d in range(5, 10) for i in rng.choice([j for j in new_pool if y[j] == d], k, replace=False)]
        for plan in plans:
            torch.manual_seed(draw)                   # 모든 방법이 같은 무작위 출발점에서 시작
            model = new_model(plan)
            trainable = [p for p in model.parameters() if p.requires_grad]
            train(model, trainable, X[pick], y[pick] - 5, steps=150, lr=lrs[plan])
            scores["centred"][plan].append(accuracy(model, Xn_centred, yn))
            scores["off-centre"][plan].append(accuracy(model, Xn_moved, yn))
    for test in results:
        for plan in plans:
            results[test][plan].append(float(np.mean(scores[test][plan])))

for test in results:
    print(f"\nnew task (5-9), {test} test pictures, accuracy averaged over {draws} random picks")
    print(f"{'pictures per digit':>18} " + " ".join(f"{p:>22}" for p in plans))
    for row, k in enumerate(ks):
        print(f"{k:>18} " + " ".join(f"{results[test][p][row]:22.3f}" for p in plans))

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, test in zip(axes, results):
    for plan, style in zip(plans, ["o-", "x:", "s-", "^-"]):
        ax.plot(ks, results[test][plan], style, label=plan)
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("labelled pictures per digit (5-9)")
    ax.set_title(f"{test} test pictures")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("test accuracy")
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig("transfer.png", dpi=110)  # script-only
# notebook-only: plt.show()

# %%
# 해 보기: 1단계 학습 줄에서 `moved=False`로 바꿔 옛 과제가 옮긴 그림을 한 번도 보지
# 않게 해 보세요. 벗어난 그림에서의 이점이 줄어드나요? 또는 `ks`를 [20, 40]으로 바꿔 보세요.
