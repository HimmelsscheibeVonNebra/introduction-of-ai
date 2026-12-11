# 차원 축소: 픽셀 64개를 숫자 2개로
# 8x8 손글씨 숫자 이미지 하나는 픽셀 값 64개의 목록, 즉 64차원 공간의 점입니다.
# PCA는 숫자 이미지들이 가장 크게 달라지는 몇 개의 방향을 찾습니다. 그 방향만
# 남기면 데이터를 더 작고 단순하게 볼 수 있습니다.
# 레이블은 전혀 쓰지 않습니다. 점에 레이블로 색을 칠하는 것은 눈으로 보기 위해서일 뿐입니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

digits = load_digits()
X = digits.data                       # 1797행(이미지) x 64열(픽셀)
print("data shape:", X.shape)
print("the first image as 8x8 pixel values (0 = white, 16 = black):")
print(X[0].reshape(8, 8).astype(int))

# %%
# 처음 n개 방향(주성분)이 전체 변화의 몇 %를 담을까?
pca = PCA().fit(X)
cumulative = np.cumsum(pca.explained_variance_ratio_)
for n in [2, 5, 10, 20, 30]:
    print(f"{n:>2} components keep {cumulative[n - 1]:.0%} of the variance")

# %%
# 손으로 하는 PCA: 데이터를 중심화하고, 공분산 행렬의 고유벡터를 구합니다.
# 고유벡터는 데이터가 가장 넓게 퍼져 있는 방향입니다.
Xc = X - X.mean(axis=0)
eigvals, eigvecs = np.linalg.eigh(np.cov(Xc, rowvar=False))
top2 = eigvecs[:, np.argsort(eigvals)[::-1][:2]]
by_hand = Xc @ top2
same = np.allclose(np.abs(by_hand), np.abs(pca.transform(X)[:, :2]), atol=1e-6)
print("hand-made PCA matches scikit-learn (up to sign):", same)

# %%
# 압축: 숫자 이미지 하나를 64개 대신 n개의 숫자로 저장했다가 다시 만들어 봅니다.
rebuilt = {}
for n in [2, 10, 30]:
    pca_n = PCA(n_components=n).fit(X)
    rebuilt[n] = pca_n.inverse_transform(pca_n.transform(X[:1]))[0]
    print(f"{n:>2} numbers instead of 64: mean pixel error {np.abs(rebuilt[n] - X[0]).mean():.2f} (pixels 0-16)")

# %%
# 1797개 숫자 전체의 2차원 지도 두 장: PCA(곧게 비춘 그림자)와 t-SNE(각 점의
# 이웃만 가깝게 지키려는 지도).
xy_pca = pca.transform(X)[:, :2]
xy_tsne = TSNE(n_components=2, init="pca", random_state=0).fit_transform(X)


def same_digit_neighbour(points):
    # 모든 점에 대해, 가장 가까운 이웃이 같은 숫자의 이미지인가?
    nearest = NearestNeighbors(n_neighbors=2).fit(points).kneighbors(points)[1][:, 1]
    return (digits.target[nearest] == digits.target).mean()


print("\nshare of points whose nearest neighbour is the same digit:")
print(f"  all 64 pixels : {same_digit_neighbour(X):.0%}")
print(f"  PCA, 2 numbers: {same_digit_neighbour(xy_pca):.0%}")
print(f"  t-SNE map     : {same_digit_neighbour(xy_tsne):.0%}")

# %%
# 윗줄: 숫자 하나를 2개, 10개, 30개의 숫자로 다시 만든 모습. 아랫줄: 지도 두 장.
fig = plt.figure(figsize=(10, 7.2))
grid = fig.add_gridspec(2, 4, height_ratios=[1, 2.3])
pictures = [("original (64)", X[0])] + [(f"from {n} numbers", rebuilt[n]) for n in [2, 10, 30]]
for col, (title, image) in enumerate(pictures):
    ax = fig.add_subplot(grid[0, col])
    ax.imshow(image.reshape(8, 8), cmap="gray_r", vmin=0, vmax=16)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
for col, (title, xy) in enumerate([("PCA: 2 principal components", xy_pca), ("t-SNE map", xy_tsne)]):
    ax = fig.add_subplot(grid[1, 2 * col:2 * col + 2])
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=digits.target, cmap="tab10", s=5)
    ax.set_title(title)
fig.colorbar(sc, ax=ax, ticks=range(10), label="digit (used only for colour)")
fig.tight_layout()
fig.savefig("pca_digits.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# 해 보기: 픽셀 64개 전부로, 그리고 처음 주성분 10개만으로 최근접 이웃 분류기를
# 학습해 정확도와 속도를 비교하세요. 그다음 다시 만들기에서 n = 5도 해 보세요.
