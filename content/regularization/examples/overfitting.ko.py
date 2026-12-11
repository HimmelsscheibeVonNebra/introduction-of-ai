# 과적합: 배우는 대신 외워 버리기
# 예제보다 가중치가 훨씬 많은 신경망은 손글씨 숫자 300장을
# 완벽하게 외울 수 있습니다. 학습 손실과 검증 손실을 지켜보고,
# 과적합을 막으려고 가중치 감쇠, 드롭아웃, 조기 종료를 써 봅니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# CPU 스레드 하나: 실행할 때마다 숫자가 정확히 똑같이 나옵니다.
torch.set_num_threads(1)

# %%
# 그림을 세 묶음으로 나눕니다. 배울 300장(학습), 판단하고 고르는 데 쓸 600장(검증),
# 그리고 마지막까지 건드리지 않고 남겨 둘 나머지(테스트)입니다.
digits = load_digits()
X = digits.data / 16.0                    # 그림 한 장에 픽셀 값 64개, 0~1로 맞춤
y = digits.target
X_train, X_rest, y_train, y_rest = train_test_split(X, y, train_size=300, random_state=0, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, train_size=600, random_state=0, stratify=y_rest)
print("pictures in train / validation / test:", len(X_train), len(X_val), len(X_test))

# PyTorch는 텐서(기울기를 계산할 수 있는 배열)로 일하므로 한 번 바꿔 둡니다.
def tensors(images, labels):
    return torch.tensor(images, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)


train_x, train_y = tensors(X_train, y_train)
val_x, val_y = tensors(X_val, y_val)
test_x, test_y = tensors(X_test, y_test)

# %%
# 그림 300장에는 너무 큰 신경망: 64 -> 256 -> 256 -> 점수 10개.
# (64*256 + 256) + (256*256 + 256) + (256*10 + 10) = 학습할 숫자 84,234개.
# nn.Dropout(p)는 학습하는 동안 단위의 무작위 비율 p를 꺼 둡니다.
def make_net(dropout):
    return nn.Sequential(
        nn.Linear(64, 256), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(256, 256), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(256, 10),
    )


# 여러 에폭 동안 학습하면서 에폭마다 손실을 기록합니다. 여기서 한 에폭은
# 그림 300장 전체를 한꺼번에 쓴 한 걸음입니다. 기록하는 손실은 드롭아웃을 끄는
# "eval" 모드에서 재므로 드롭아웃의 방해를 받지 않습니다.
def fit(weight_decay, dropout, epochs=300):
    torch.manual_seed(0)                                 # 매번 같은 시작 가중치
    net = make_net(dropout)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for epoch in range(epochs):
        net.train()                                      # 학습 모드: 드롭아웃이 켜져 있습니다
        optimizer.zero_grad()                            # 이전 기울기를 지웁니다
        loss_fn(net(train_x), train_y).backward()        # 순전파, 그다음 역전파
        optimizer.step()                                 # AdamW 한 걸음
        net.eval()                                       # 평가 모드: 드롭아웃이 꺼져 있습니다
        with torch.no_grad():                            # 잴 때는 기울기가 필요 없습니다
            train_loss = loss_fn(net(train_x), train_y).item()
            val_out = net(val_x)
            val_loss = loss_fn(val_out, val_y).item()
            val_acc = (val_out.argmax(dim=1) == val_y).float().mean().item()
        history.append((train_loss, val_loss, val_acc))
    return net, np.array(history)


# %%
# 규제만 다른 네 번의 학습.
settings = {"plain": (0.0, 0.0), "weight decay 3": (3.0, 0.0),
            "dropout 0.5": (0.0, 0.5), "both": (3.0, 0.5)}
runs = {}
for name, (wd, p) in settings.items():
    runs[name] = fit(wd, p)[1]

# 몇몇 에폭에서의 학습 손실, 검증 손실, 검증 정확도
for name, h in runs.items():
    print(f"\n{name}")
    for epoch in (25, 50, 100, 200, 300):
        train_loss, val_loss, val_acc = h[epoch - 1]
        print(f"  epoch {epoch:3}  train loss {train_loss:.3f}  val loss {val_loss:.3f}  val acc {val_acc:.3f}")

# %%
# 조기 종료: 가장 좋은 시점은 검증 손실이 가장 낮은 에폭입니다.
print()
for name, h in runs.items():
    best = int(h[:, 1].argmin()) + 1
    print(f"{name:15} lowest val loss {h[:, 1].min():.3f} at epoch {best:3};  at epoch 300 it is {h[-1, 1]:.3f}")

# 평범한 신경망을 가장 좋은 에폭에서 멈추고, 건드리지 않은 테스트 그림으로 잽니다.
best_plain = int(runs["plain"][:, 1].argmin()) + 1
for label, epochs in [("plain, trained to epoch 300", 300), (f"plain, stopped at epoch {best_plain}", best_plain)]:
    net, _ = fit(0.0, 0.0, epochs)
    net.eval()
    with torch.no_grad():
        test_acc = (net(test_x).argmax(dim=1) == test_y).float().mean().item()
    print(f"{label:30} test accuracy {test_acc:.3f}")

# %%
# 그림: 학습 곡선. 왼쪽은 평범한 신경망입니다. 학습 손실은 계속
# 0을 향해 내려가지만, 검증 손실은 가장 좋은 에폭 뒤에 다시 올라갑니다.
# 오른쪽은 네 번의 학습 모두의 검증 손실입니다.
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
epochs_axis = np.arange(1, 301)
h = runs["plain"]
axes[0].plot(epochs_axis, h[:, 0], label="train loss", lw=2)
axes[0].plot(epochs_axis, h[:, 1], label="validation loss", lw=2)
axes[0].axvline(best_plain, color="gray", ls="--")
axes[0].annotate(f"early stopping:\nepoch {best_plain}", (best_plain, 0.6), xytext=(best_plain + 15, 0.6))
axes[0].set_title("Plain network: memorizing the training set")
for name, h in runs.items():
    axes[1].plot(epochs_axis, h[:, 1], label=name, lw=2)
axes[1].set_title("Validation loss with and without regularization")
for ax in axes:
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend()
axes[1].set_ylim(0.15, 0.6)               # 흥미로운 부분을 확대합니다
fig.tight_layout()
fig.savefig("overfitting.png", dpi=100)  # script-only

# %%
# 해 보기: 드롭아웃을 0.5에서 0.8로, 또는 가중치 감쇠를 3에서 10으로 바꿔 보세요. 어떤 곡선이 움직이나요?
# 해 보기: 그림 300장 대신 100장으로 학습해 보세요(train_size=100). 격차가 커지나요?
