# 결정 트리: 데이터에서 배운 읽을 수 있는 규칙
# 트리는 한 단계마다 특징 하나에 대한 예/아니오 질문을 던집니다. 질문을 고르는 기준은,
# 나뉜 두 그룹이 가능한 한 "순수"해지는 것입니다. 먼저 순수한 정도(지니 불순도)를
# 손으로 재 보고, 그다음 scikit-learn으로 진짜 트리를 키웁니다.

# %%
import numpy as np
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text


# 지니 불순도는 그룹이 얼마나 뒤섞였는지 잽니다. 0이면 모든 항목의 레이블이 같고(순수),
# 레이블이 두 종류인 그룹이 가장 많이 섞이면 0.5입니다.
# 공식: 1 빼기, 레이블마다 (그 레이블의 비율)의 제곱을 모두 더한 값.
def gini(labels):
    _, counts = np.unique(labels, return_counts=True)
    share = counts / counts.sum()
    return 1 - np.sum(share ** 2)


# %%
# 작은 표로 손계산: 학생 열 명의 공부 시간과 합격 여부(1 = 합격).
# "t시간보다 오래 공부했나요?"라는 질문 중 어느 것이 둘을 가장 잘 가를까요?
hours = np.array([1, 2, 2, 3, 4, 5, 6, 7, 8, 9])
passed = np.array([0, 0, 0, 0, 0, 1, 0, 1, 1, 1])
print(f"Gini of all ten students: {gini(passed):.3f}   (4 passed, 6 failed: quite mixed)")

print("\nthreshold   left gini   right gini   weighted gini")
best_t, best_w = None, 1.0
for t in [1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5]:
    left = passed[hours <= t]        # t시간 이하 공부한 학생들
    right = passed[hours > t]        # t시간보다 오래 공부한 학생들
    # 가중 평균: 사람 수가 많은 그룹이 더 크게 반영됩니다.
    weighted = (len(left) * gini(left) + len(right) * gini(right)) / len(passed)
    print(f"   {t:>4}      {gini(left):.3f}       {gini(right):.3f}        {weighted:.3f}")
    if weighted < best_w:
        best_t, best_w = t, weighted
print(f"\nbest question: studied more than {best_t} hours?  (weighted Gini {best_w:.3f})")

# %%
# 이제 진짜 데이터: 세 품종(포도 종류)의 와인 178병, 각각 화학 측정값 13개.
# 30%는 시험용으로 따로 둡니다.
data = load_wine()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.3, random_state=1, stratify=data.target)
print(f"\nGini impurity of the whole wine training set: {gini(y_train):.3f}  (0 = pure)")

# 작은 트리를 키웁니다. max_depth=2는 질문을 연달아 최대 두 번까지만 허용합니다.
tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X_train, y_train)
print("\nA depth-2 tree, as rules:")
print(export_text(tree, feature_names=list(data.feature_names)))
print(f"test accuracy: {tree.score(X_test, y_test):.3f}")

# %%
# 맨 위 질문을 학생 표에서 했던 방식 그대로 손으로 확인합니다.
f = tree.tree_.feature[0]            # 맨 위 질문이 쓰는 특징
t = tree.tree_.threshold[0]          # 그리고 그 기준값
left, right = y_train[X_train[:, f] <= t], y_train[X_train[:, f] > t]
weighted = (len(left) * gini(left) + len(right) * gini(right)) / len(y_train)
print(f"first split: {data.feature_names[f]} <= {t:.2f}")
print(f"  Gini left {gini(left):.3f}, right {gini(right):.3f}, weighted {weighted:.3f}")

# %%
# 트리는 얼마나 깊어야 할까요? 와인 문제는 쉬우니, 더 어려운 유방암 데이터
# (환자 569명, 측정값 30개)로 득실을 봅니다.
Xc, yc = load_breast_cancer(return_X_y=True)
Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    Xc, yc, test_size=0.3, random_state=3, stratify=yc)
print("\nbreast cancer:  depth  leaves  train acc  test acc")
for depth in [1, 2, 3, 4, 6, 8, None]:        # None = 제한 없음
    m = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(Xc_train, yc_train)
    print(f"               {str(depth):>5}  {m.get_n_leaves():>6}  "
          f"{m.score(Xc_train, yc_train):9.3f}  {m.score(Xc_test, yc_test):8.3f}")

# %%
# 해 보기: 제한 없는 트리는 훈련 데이터에서는 완벽하지만 새 데이터에서는 더 나쁩니다.
# 잡음까지 외웠기 때문입니다. 깊이 반복문을 max_depth 대신 min_samples_leaf=10으로
# 다시 돌려 보세요. 잎의 크기를 제한해도 트리가 같은 방식으로 보호되나요?
