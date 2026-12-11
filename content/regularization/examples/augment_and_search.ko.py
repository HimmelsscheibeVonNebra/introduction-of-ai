# 데이터 증강과 하이퍼파라미터 탐색
# 1부: 숫자를 옮겨서 학습 그림을 더 만들고, 눈으로 보고,
# 도움이 되는지 솔직하게 확인합니다. 2부: 검증 데이터로 학습률과 가중치
# 감쇠를 고르며, 격자 탐색과 무작위 탐색을 비교합니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import shift
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.set_num_threads(1)   # CPU 스레드 하나: 실행할 때마다 같은 숫자

# 과적합 예제와 같은 세 묶음: 학습 300장, 검증 600장, 나머지는 테스트
digits = load_digits()
X = digits.data / 16.0
y = digits.target
X_train, X_rest, y_train, y_rest = train_test_split(X, y, train_size=300, random_state=0, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, train_size=600, random_state=0, stratify=y_rest)

# %%
# 증강: 모든 그림을 위, 아래, 왼쪽, 오른쪽으로 한 픽셀씩 옮깁니다. 라벨
# (어떤 숫자인지)은 바뀌지 않으므로 학습 그림이 5배가 됩니다.
def augment(images, labels):
    pictures = images.reshape(-1, 8, 8)               # 다시 8 x 8 그림으로
    all_images, all_labels = [pictures], [labels]
    for move in [(0, 1), (0, -1), (1, 0), (-1, 0)]:   # 옮길 만큼 (행, 열)
        moved = np.stack([shift(p, move, order=0, mode="constant") for p in pictures])
        all_images.append(moved)
        all_labels.append(labels)
    return np.concatenate(all_images).reshape(-1, 64), np.concatenate(all_labels)


X_aug, y_aug = augment(X_train, y_train)
print("training pictures before / after augmentation:", len(X_train), len(X_aug))

# 숫자 하나와 옮긴 복사본 네 개를 봅니다
fig, axes = plt.subplots(1, 5, figsize=(9, 2))
titles = ["original", "right", "left", "down", "up"]
for k, ax in enumerate(axes):
    ax.imshow(X_aug[k * len(X_train)].reshape(8, 8), cmap="gray_r")   # 각 묶음의 0번 그림
    ax.set_title(titles[k])
    ax.axis("off")
fig.tight_layout()
fig.savefig("augmentation.png", dpi=100)  # script-only

# %%
# 작은 신경망과, 그것을 학습시키고 검증 정확도를 돌려주는 함수.
def train_and_score(images, labels, lr, weight_decay, epochs=150, seed=0):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    x = torch.tensor(images, dtype=torch.float32)
    t = torch.tensor(labels, dtype=torch.long)
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss_fn(net(x), t).backward()
        optimizer.step()
    with torch.no_grad():
        predictions = net(torch.tensor(X_val, dtype=torch.float32)).argmax(dim=1)
    return (predictions == torch.tensor(y_val)).float().mean().item()


# 여기서는 증강이 도움이 될까요? 같은 신경망, 같은 설정, 무작위 시드 세 개.
for seed in range(3):
    plain = train_and_score(X_train, y_train, 1e-3, 0.0, seed=seed)
    augmented = train_and_score(X_aug, y_aug, 1e-3, 0.0, seed=seed)
    print(f"seed {seed}: validation accuracy plain {plain:.3f}   with shifted copies {augmented:.3f}")

# %%
# 하이퍼파라미터 탐색. 학습률과 가중치 감쇠의 조합 9개를 시도하고
# 각 조합을 검증 데이터로 판단합니다(테스트 데이터로는 절대 하지 않습니다).
# 격자 탐색: 각각 값 3개, 3 x 3 = 9개 조합.
grid = [(lr, wd) for lr in (1e-4, 1e-3, 1e-2) for wd in (0.01, 0.1, 1.0)]

# 무작위 탐색: 조합 9개, 각 숫자를 로그 척도에서 무작위로 뽑습니다.
# 10 ** uniform(-4, -1)은 0.0001과 0.1 사이의 수이며, 10의 거듭제곱 구간마다
# 뽑힐 확률이 같습니다.
rng = np.random.default_rng(0)
random_trials = [(10 ** rng.uniform(-4, -1), 10 ** rng.uniform(-2, 1)) for _ in range(9)]

for name, trials in [("grid", grid), ("random", random_trials)]:
    print(f"\n{name} search")
    results = []
    for lr, wd in trials:
        acc = train_and_score(X_train, y_train, lr, wd, epochs=100)
        results.append((acc, lr, wd))
        print(f"  learning rate {lr:.5f}  weight decay {wd:.3f}  validation accuracy {acc:.3f}")
    best = max(results)
    print(f"  best: learning rate {best[1]:.5f}, weight decay {best[2]:.3f} -> {best[0]:.3f}")
    print(f"  different learning rates tried: {len(set(r[1] for r in results))}")

# %%
# 해 보기: 증강에 옮긴 복사본 4개(대각선 이동)를 더 추가해 보세요. 결과가 바뀌나요?
# 해 보기: 9개 대신 무작위 조합 20개를 탐색해 보세요. 가장 좋은 값이 얼마나 자주 바뀌나요?
