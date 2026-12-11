# 다른 모양의 군집: 계층적 군집화와 DBSCAN
# 계층적 군집화는 모든 점을 따로 두고 시작해, 가장 가까운 두 그룹을 계속
# 합칩니다. 합친 기록은 나무 모양으로 그립니다. DBSCAN은 붐비는 영역을 따라
# 그룹을 키우고, 외톨이 점은 "잡음"이라고 부릅니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score

# %%
# 손으로 하는 계층적 군집화: 지도 위 친구 다섯 명의 집 (단위 km).
names = ["Ana", "Ben", "Cho", "Dev", "Eli"]
homes = np.array([[0, 0], [1, 0], [5, 4], [6, 4], [6, 6]], dtype=float)
groups = [[i] for i in range(len(homes))]      # 집마다 혼자서 한 그룹으로 시작


def group_distance(a, b):
    # "단일 연결": 두 그룹에서 가장 가까운 두 구성원 사이의 거리.
    return min(np.linalg.norm(homes[i] - homes[j]) for i in a for j in b)


while len(groups) > 1:
    # 모든 그룹 쌍의 거리를 재고, 가장 가까운 쌍을 합칩니다.
    pairs = [(group_distance(groups[a], groups[b]), a, b)
             for a in range(len(groups)) for b in range(a + 1, len(groups))]
    d, a, b = min(pairs)
    print(f"merge {[names[i] for i in groups[a]]} + {[names[i] for i in groups[b]]} at distance {d:.2f}")
    merged = groups[a] + groups[b]
    groups = [g for n, g in enumerate(groups) if n not in (a, b)] + [merged]

# %%
# SciPy도 같은 방식으로 합칩니다. 결과 표의 2번 열에 합친 거리가 들어 있습니다.
tree = linkage(homes, method="single")
print("SciPy merge distances:", tree[:, 2].round(2).tolist())

# %%
# 서로 맞물린 반달 두 개. k-means는 둥근 그룹을 찾지만, DBSCAN은 붐비는
# 영역을 따라가므로 어떤 모양의 그룹이든 찾을 수 있습니다.
Xm, ym = make_moons(n_samples=400, noise=0.06, random_state=0)
km = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(Xm)
db = DBSCAN(eps=0.2, min_samples=5).fit_predict(Xm)
print(f"\nmoons, ARI:  k-means {adjusted_rand_score(ym, km):.3f}   DBSCAN {adjusted_rand_score(ym, db):.3f}"
      f"   (DBSCAN noise points: {(db == -1).sum()})")

# DBSCAN의 반지름 eps가 무엇을 "붐빈다"고 볼지 정합니다. 레이블 -1은 잡음입니다.
print("\nDBSCAN with different radii (min_samples=5):")
for eps in [0.05, 0.1, 0.2, 0.5]:
    lab = DBSCAN(eps=eps, min_samples=5).fit_predict(Xm)
    print(f"  eps={eps:<4}  clusters {len(set(lab) - {-1})}   noise points {(lab == -1).sum()}")

# %%
# 합친 기록의 나무를 그리고, 반달에서의 k-means와 DBSCAN을 그립니다.
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
dendrogram(tree, labels=names, ax=axes[0])
axes[0].set_title("dendrogram of the five homes")
axes[0].set_ylabel("merge distance (km)")
axes[1].scatter(Xm[:, 0], Xm[:, 1], c=km, cmap="coolwarm", s=8)
axes[1].set_title("k-means on two moons")
axes[2].scatter(Xm[:, 0], Xm[:, 1], c=db, cmap="coolwarm", s=8)
axes[2].set_title("DBSCAN on two moons")
fig.tight_layout()
fig.savefig("hierarchy_dbscan.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# 해 보기: Eli의 집을 (20, 20)으로 옮기고 다시 합쳐 보세요. Eli는 언제 합류하나요?
# 그다음 eps=0.2에서 DBSCAN에 min_samples=15를 줘 보세요. 무엇이 바뀌고, 왜 그런가요?
