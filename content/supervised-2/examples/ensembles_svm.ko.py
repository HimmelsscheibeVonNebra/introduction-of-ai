# 트리 하나보다 트리 여러 개가 낫고, 커널은 직선을 휘게 한다
# 먼저 손으로 표 수를 세어 앙상블의 아이디어를 봅니다. 그다음 결정 트리 하나,
# 랜덤 포레스트(배깅), 그래디언트 부스팅, 서포트 벡터 머신 두 가지를 두 문제에서
# 5겹 교차검증으로 비교합니다. 문제는 휘어진 2차원 "반달"과 유방암 데이터입니다.

# %%
import math

import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer, make_moons
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# %%
# 투표가 왜 도움이 될까요? 투표자 한 명이 70%의 확률로 맞히고, 투표자들의 실수는
# 서로 독립적이라고 합시다.
# 세 명이면 다수결이 맞으려면 셋 모두 맞히거나, 정확히 둘이 맞혀야 합니다.
p = 0.7
three = p ** 3 + 3 * p ** 2 * (1 - p)
print(f"3 voters, each right {p:.0%}: the majority is right {three:.3f} of the time")


# 홀수 n명일 때도 같습니다. n/2보다 많은 사람이 맞히는 경우를 모두 더합니다.
# math.comb(n, k)는 n명 중 맞힌 k명을 고르는 방법의 수입니다.
def majority_right(n, p):
    return sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n // 2 + 1, n + 1))


for n in [1, 3, 11, 101]:
    print(f"{n:>3} voters: {majority_right(n, p):.3f}")
print("(This only works if the mistakes are independent. A forest tries to make them so.)")

# %%
# 문제 두 개와 모델 다섯 개. SVM은 숫자의 크기에 민감하므로, 파이프라인이 먼저 모든
# 특징의 크기를 맞춥니다(StandardScaler).
problems = {
    "moons": make_moons(n_samples=400, noise=0.3, random_state=0),
    "breast cancer": load_breast_cancer(return_X_y=True),
}
models = {
    "decision tree": DecisionTreeClassifier(random_state=0),
    "random forest (200 trees)": RandomForestClassifier(n_estimators=200, random_state=0),
    "gradient boosting": GradientBoostingClassifier(random_state=0),
    "SVM, linear kernel": make_pipeline(StandardScaler(), SVC(kernel="linear")),
    "SVM, RBF kernel": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
}

# 5겹 교차검증: 데이터를 5조각으로 나눠 4조각으로 학습하고 나머지 1조각으로 시험합니다.
# 모든 조각이 한 번씩 시험 조각이 되도록 5번 반복합니다.
print(f"\n{'model':27}" + "".join(f"{p:>18}" for p in problems))
for name, model in models.items():
    row = []
    for X, y in problems.values():
        scores = cross_val_score(model, X, y, cv=5)
        row.append(f"{scores.mean():.3f} ± {scores.std():.3f}")
    print(f"{name:27}" + "".join(f"{r:>18}" for r in row))

# %%
# 랜덤 포레스트 속을 들여다봅니다. 트리마다 행의 무작위 표본(중복을 허용해서 뽑는
# "부트스트랩")과 특징의 무작위 일부만 보므로, 트리들이 서로 다릅니다.
X, y = problems["breast cancer"]
forest = RandomForestClassifier(n_estimators=200, random_state=0).fit(X, y)
trees = forest.estimators_
single = [t.predict(X) for t in trees[:25]]
agree = np.mean([np.mean(a == b) for i, a in enumerate(single) for b in single[i + 1:]])
print(f"\naverage agreement between two trees of the forest: {agree:.3f}")

# 포레스트가 가장 많이 기대는 특징은 무엇일까요?
names = load_breast_cancer().feature_names
top = np.argsort(forest.feature_importances_)[::-1][:5]
print("most important features:", [(str(names[i]), round(float(forest.feature_importances_[i]), 3)) for i in top])

# %%
# 반달 데이터에서 모델마다 경계를 어디에 두는지 그립니다. 색은 예측한 클래스입니다.
Xm, ym = problems["moons"]
gx, gy = np.meshgrid(np.linspace(Xm[:, 0].min() - 0.5, Xm[:, 0].max() + 0.5, 200),
                     np.linspace(Xm[:, 1].min() - 0.5, Xm[:, 1].max() + 0.5, 200))
grid = np.column_stack([gx.ravel(), gy.ravel()])
fig, axes = plt.subplots(1, 5, figsize=(16, 3.4))
for ax, (name, model) in zip(axes, models.items()):
    model.fit(Xm, ym)
    ax.contourf(gx, gy, model.predict(grid).reshape(gx.shape), alpha=0.3, cmap="coolwarm")
    ax.scatter(Xm[:, 0], Xm[:, 1], c=ym, cmap="coolwarm", s=6)
    ax.set_title(name, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
fig.savefig("ensembles_svm.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# 해 보기: 랜덤 포레스트의 n_estimators를 1, 10, 50으로 바꿔 표를 다시 만들어 보세요.
# 트리를 더해도 더는 도움이 안 되는 지점은 어디인가요? 그다음 반달 데이터에서 RBF SVM에
# C=0.01과 C=100을 주고, 어느 쪽이 구불구불한 경계를 그리는지, 왜 그런지 생각해 보세요.
