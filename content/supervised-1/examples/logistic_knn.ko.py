# 분류: 로지스틱 회귀와 k-최근접 이웃
# 로지스틱 회귀는 점수를 확률로 바꾸고 곧은 경계선 하나를 긋습니다. k-NN은 일부러
# 경계를 긋지 않습니다. 가장 가까운 학습 점 k개가 투표합니다. 먼저 시그모이드와 손실을
# 손으로 보고, 그릴 수 있는 휘어진 2차원 장난감 문제를 풀고, 마지막으로 실제 의료
# 데이터를 다룹니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer, make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def sigmoid(z):
    # 어떤 수든 0과 1 사이로 눌러 줍니다.
    return 1 / (1 + np.exp(-z))


# %%
# 시그모이드를 손으로: 아주 작은 점수 -> 0 근처, 0 -> 0.5, 아주 큰 점수 -> 1 근처.
for z in [-4, -2, 0, 2, 4]:
    print(f"score {z:2} -> probability {sigmoid(z):.3f}")

# 진짜 클래스가 1일 때의 교차 엔트로피 손실: -log(p). 자신 있게 틀리면 크게 벌 받습니다.
for p in [0.9, 0.6, 0.1]:
    print(f"model says P(class 1) = {p}: loss = {-np.log(p):.3f}")

# %%
# 휘어진 장난감 문제: 서로 맞물린 반달 두 개, 점 300개.
X, y = make_moons(n_samples=300, noise=0.35, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

models = {
    "logistic regression": LogisticRegression(),
    "k-NN, k=1": KNeighborsClassifier(1),
    "k-NN, k=15": KNeighborsClassifier(15),
    "k-NN, k=100": KNeighborsClassifier(100),
}
for name, model in models.items():
    model.fit(X_train, y_train)
    print(f"{name:20} train {model.score(X_train, y_train):.2f}   test {model.score(X_test, y_test):.2f}")

# %%
# 평면의 모든 점을 예측 확률로 색칠합니다. 검은 선은 확률이 정확히 0.5인 곳, 곧
# 결정 경계입니다.
# (meshgrid는 평면 위에 300 x 300 격자점을 촘촘히 깔고, ravel과 column_stack은
# 그것을 모델이 예측할 수 있는 (x, y) 짝의 목록으로 바꿉니다.)
xx, yy = np.meshgrid(np.linspace(-2, 3, 300), np.linspace(-1.5, 2, 300))
grid = np.column_stack([xx.ravel(), yy.ravel()])
fig, axes = plt.subplots(1, 4, figsize=(12, 3), sharey=True)
for ax, (name, model) in zip(axes, models.items()):
    zz = model.predict_proba(grid)[:, 1].reshape(xx.shape)
    ax.contourf(xx, yy, zz, levels=20, cmap="RdBu", alpha=0.7)
    ax.contour(xx, yy, zz, levels=[0.5], colors="black", linewidths=1)
    ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap="RdBu", edgecolor="k", s=12)
    ax.set_title(name)
fig.tight_layout()
fig.savefig("boundaries.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# 실제 데이터: 유방 조직 표본 569개, 표본마다 측정값 30개, 양성 또는 악성.
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, random_state=0, stratify=data.target)
print("two of the 30 measurements, first sample:",
      f"mean area {data.data[0, 3]:.0f}, mean smoothness {data.data[0, 4]:.3f}")
for name, clf in [("logistic regression, scaled", make_pipeline(StandardScaler(), LogisticRegression())),
                  ("k-NN, k=5, raw features", KNeighborsClassifier(5)),
                  ("k-NN, k=5, scaled", make_pipeline(StandardScaler(), KNeighborsClassifier(5)))]:
    clf.fit(X_train, y_train)
    print(f"{name:28} test accuracy {clf.score(X_test, y_test):.3f}")

# %%
# 해 보기: 반달 셀에서 k=5와 k=40인 k-NN을 models에 추가해 보세요. 어느 k의 테스트
# 정확도가 가장 높나요? 학습 데이터에서 가장 좋은 k와 같은가요?
