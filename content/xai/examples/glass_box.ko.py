# 유리 상자 모델: 모델에서 바로 읽어 내는 설명
# 어떤 모델은 읽을 수 있을 만큼 단순합니다. 가중치를 준 합(로지스틱 회귀)이나
# 몇 개의 "만약 ~라면" 규칙(작은 결정 트리)이 그렇습니다. 지어낸 대출 데이터로
# 두 모델을 학습하고, 설명을 모델에서 바로 읽은 다음, 그렇게 간단히 읽을 수
# 없는 블랙박스 모델과 정확도를 비교합니다.

# %%
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

# 지어낸 대출 신청자들 (explain_tabular.py와 같은 데이터: 같은 시드, 같은 규칙).
rng = np.random.default_rng(0)
n = 4000
FEATURES = ["income", "debt_ratio", "years_employed", "late_payments", "age"]
income = rng.normal(50, 15, n).clip(10, 120)     # 소득, 연 천 단위
debt_ratio = rng.beta(2, 5, n)                   # 소득 중 빚 갚는 데 쓰는 비율, 0과 1 사이
years = rng.exponential(5, n).clip(0, 40)        # 지금 직장에 다닌 햇수
late = rng.poisson(0.7, n)                       # 과거에 연체한 횟수
age = rng.normal(40, 12, n).clip(20, 75)
X = np.column_stack([income, debt_ratio, years, late, age])

# 누가 갚을지 정하는 숨은 규칙. 나이는 쓰지 않습니다.
logit = 0.04 * (income - 50) - 4.0 * (debt_ratio - 0.3) + 0.08 * years - 0.9 * late + 0.6
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)     # 1 = 갚음, 0 = 갚지 못함
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
print(f"{len(X_train)} training and {len(X_test)} test applicants; {y.mean():.0%} repaid")

# %%
# 모델 1: 로지스틱 회귀. 이 모델의 설명은 특징마다 가중치 하나와 시작 점수가
# 전부입니다.
logreg = LogisticRegression(max_iter=1000).fit(X_train, y_train)
print(f"logistic regression test accuracy {logreg.score(X_test, y_test):.3f}")
print("learned weights (the hidden rule used +0.04, -4.0, +0.08, -0.9 and 0 for age):")
for name, w in zip(FEATURES, logreg.coef_[0]):
    print(f"  {name:15} {w:+.4f}")
print(f"  {'starting score':15} {logreg.intercept_[0]:+.4f}")

# %%
# 신청자 한 명을 손으로 설명하기: 특징마다 가중치 x 값을 점수에 더하고,
# 시그모이드 1 / (1 + e^(-점수))가 점수를 확률로 바꿉니다.
x = X_test[0]
score = logreg.intercept_[0]
print(f"  {'starting score':15} {score:+.4f}")
for name, w, v in zip(FEATURES, logreg.coef_[0], x):
    print(f"  {name:15} {w:+.4f} x {v:7.3f} = {w * v:+.3f}")
    score = score + w * v
prob = 1 / (1 + np.exp(-score))
print(f"total score {score:+.3f} -> P(repaid) {prob:.3f}   (scikit-learn says {logreg.predict_proba(x[None])[0, 1]:.3f})")

# %%
# 모델 2: 질문을 연달아 두 번까지만 할 수 있는 결정 트리. 누구나 따라갈 수
# 있는 "만약 ~라면" 규칙으로 출력됩니다.
tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X_train, y_train)
print(export_text(tree, feature_names=FEATURES, decimals=2))
print(f"depth-2 tree test accuracy {tree.score(X_test, y_test):.3f}")

# %%
# 비교용 블랙박스: 그래디언트 부스팅은 작은 트리 100개를 더한 것입니다.
boost = GradientBoostingClassifier(random_state=0).fit(X_train, y_train)
print("test accuracy:")
print(f"  logistic regression {logreg.score(X_test, y_test):.3f}")
print(f"  depth-2 tree        {tree.score(X_test, y_test):.3f}")
print(f"  gradient boosting   {boost.score(X_test, y_test):.3f}")

# %%
# 여기서는 읽을 수 있는 가중합이 블랙박스보다 오히려 조금 더 정확합니다. 숨은
# 규칙도 마침 가중합이기 때문입니다. 가중치는 그 규칙에 가깝고, 나이의
# 가중치는 0에 가깝습니다. 유리 상자 모델이 이 정도로 좋다면, 그 설명은 모델을
# 근사한 것이 아니라 모델 그 자체입니다.
# 해 보기: 트리에 max_depth=3이나 4를 주어 보세요. 정확도는 어떻게 바뀌고,
# 규칙은 여전히 읽을 수 있나요?
