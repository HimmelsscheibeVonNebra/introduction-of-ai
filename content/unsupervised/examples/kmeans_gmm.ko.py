# k-means 직접 만들기, 그리고 가우스 혼합이 더 나은 경우
# k-means는 두 단계를 되풀이해 그룹을 만듭니다. 모든 점을 가장 가까운 중심에
# 배정하고, 모든 중심을 자기 점들의 한가운데로 옮깁니다. 가우스 혼합 모델(GMM)은
# 그보다 부드러운 방법으로, 그룹마다 모양까지 배웁니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

# %%
# 손으로 하는 준비 운동: 직선 위의 숫자 여섯 개(학생 여섯 명의 쪽지시험 점수라고
# 생각하세요)를 k = 2개 그룹으로 나눕니다. 두 중심은 처음 두 숫자에서 출발합니다.
points = np.array([1.0, 2.0, 3.0, 10.0, 11.0, 13.0])
centres = np.array([1.0, 2.0])
group = None
for step in range(1, 10):
    # 할당 단계: 모든 점에서 모든 중심까지의 거리를 재고,
    # 점마다 가장 가까운 중심의 번호를 고릅니다.
    distance = np.abs(points[:, None] - centres[None, :])
    new_group = distance.argmin(axis=1)
    if group is not None and (new_group == group).all():
        print(f"step {step}: nothing changed, so k-means has finished")
        break
    group = new_group
    # 갱신 단계: 각 중심을 자기 점들의 평균으로 옮깁니다.
    centres = np.array([points[group == j].mean() for j in range(2)])
    print(f"step {step}: groups {group.tolist()}  ->  centres {centres.round(2).tolist()}")

# 관성(inertia): 각 점에서 자기 중심까지 거리의 제곱을 모두 더한 값.
inertia = ((points - centres[group]) ** 2).sum()
print(f"inertia = {inertia:.2f}")


# %%
# 같은 두 단계를 2차원 점에 대해, 함수로 한 번만 써 둡니다.
def kmeans(X, k, rng, iters=100):
    # 데이터 점 k개를 무작위로 골라 첫 중심으로 삼습니다.
    centres = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        # 모든 점(행)에서 모든 중심(열)까지의 거리의 제곱.
        dist = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        labels = dist.argmin(axis=1)                                     # 할당 단계
        new = np.array([X[labels == j].mean(axis=0) for j in range(k)])  # 갱신 단계
        if np.allclose(new, centres):                                    # 아무것도 안 움직임: 끝
            break
        centres = new
    inertia = float(dist[np.arange(len(X)), labels].sum())
    return labels, centres, inertia


# (0, 0), (4, 4), (0, 5) 주변에 점 100개씩 있는 둥근 덩어리 세 개.
rng = np.random.default_rng(0)
blobs = np.vstack([rng.normal(c, 0.6, size=(100, 2)) for c in [(0, 0), (4, 4), (0, 5)]])
blob_truth = np.repeat([0, 1, 2], 100)   # 각 점이 실제로 어느 덩어리에서 왔는지

# %%
# k 고르기: k가 커질수록 관성은 항상 작아지므로, 군집을 하나 더 늘려도
# 별 도움이 안 되기 시작하는 "팔꿈치"를 찾습니다.
print("\n k   inertia (sum of squared distances to the nearest centre)")
for k in range(1, 7):
    _, _, inertia = kmeans(blobs, k, np.random.default_rng(1))
    print(f"{k:>2}   {inertia:9.1f}")

labels, centres, _ = kmeans(blobs, 3, np.random.default_rng(1))
print("\nk-means on round blobs, agreement with the truth (ARI, 1 = perfect):",
      round(adjusted_rand_score(blob_truth, labels), 3))

# %%
# 이번에는 늘어나고 기울어진 덩어리 세 개. k-means는 둥근 그룹을 기대하지만,
# 가우스 혼합은 그룹마다 제 모양을 배웁니다.
X_raw, truth = make_blobs(n_samples=600, random_state=170)
stretched = X_raw @ np.array([[0.6, -0.6], [-0.4, 0.8]])
km_labels, _, _ = kmeans(stretched, 3, np.random.default_rng(1))
gmm = GaussianMixture(n_components=3, covariance_type="full", random_state=0).fit(stretched)
gmm_labels = gmm.predict(stretched)
print("stretched clusters, ARI:  k-means", round(adjusted_rand_score(truth, km_labels), 3),
      "  GMM", round(adjusted_rand_score(truth, gmm_labels), 3))

# GMM은 모든 점에 그룹마다의 확률을 줍니다("소프트" 할당).
probs = gmm.predict_proba(stretched)
unsure = probs.max(axis=1).argmin()      # 가장 높은 확률조차 가장 낮은 점
print("GMM soft assignment of a typical point:  ", probs[0].round(3))
print("GMM soft assignment of the least certain:", probs[unsure].round(3))

# %%
# 세 결과를 나란히 그립니다. 색 = 각 방법이 고른 그룹.
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
axes[0].scatter(blobs[:, 0], blobs[:, 1], c=labels, cmap="viridis", s=8)
axes[0].scatter(centres[:, 0], centres[:, 1], c="red", marker="x", s=80)
axes[0].set_title("k-means, round blobs")
axes[1].scatter(stretched[:, 0], stretched[:, 1], c=km_labels, cmap="viridis", s=8)
axes[1].set_title("k-means, stretched clusters")
axes[2].scatter(stretched[:, 0], stretched[:, 1], c=gmm_labels, cmap="viridis", s=8)
axes[2].set_title("Gaussian mixture (EM)")
for ax in axes:
    ax.set_aspect("equal")
fig.tight_layout()
fig.savefig("clusters.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# 해 보기: 덩어리 데이터에 시드 다섯 개(np.random.default_rng(s))로 kmeans를 돌려 보세요.
# 관성이 항상 같나요? 그다음 GMM에 covariance_type="spherical"(둥근 그룹만)을 주고
# 늘어난 군집에서 무슨 일이 일어나는지 보세요.
