# 데이터 누수: 순수한 잡음에서도 "잘 되는" 모델
# 먼저 k겹 교차검증이 데이터를 어떻게 자르는지 손으로 보여 줍니다. 그다음 무작위 특징
# 5,000개와 무작위 레이블로 된 샘플 100개를 봅니다. 배울 것이 전혀 없으므로 정직한
# 정확도는 50% 근처여야 합니다. 그런데 전체 데이터로 레이블과 가장 상관이 큰 특징
# 20개를 먼저 고르고 교차검증하면 모델이 훌륭해 보입니다. 선택을 각 겹 안에서 하면
# 그 착각이 사라집니다.

# %%
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# %%
# 0부터 9까지 번호가 붙은 항목 10개로 하는 손으로 보는 5겹 교차검증입니다. 매 회 항목의
# 5분의 1은 시험용으로 빼 두고 나머지 5분의 4로 학습합니다.
items = np.arange(10)
for round_number, (train_idx, test_idx) in enumerate(KFold(n_splits=5).split(items), start=1):
    print(f"round {round_number}: train on {train_idx.tolist()}  test on {test_idx.tolist()}")
print("every item is tested exactly once")

# 양성이 드물면 평범한 분할은 양성이 하나도 없는 겹을 만들 수 있습니다. "층화" 분할은
# 모든 겹에 양성의 비율을 똑같이 유지합니다.
labels = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
print("\npositives in each test fold (the first two items are positive):")
for name, splitter in [("plain", KFold(2)), ("stratified", StratifiedKFold(2))]:
    counts = [int(labels[test].sum()) for _, test in splitter.split(items, labels)]
    print(f"  {name:10} {counts}")

# %%
# 순수한 잡음: 샘플 100개, 각각 무작위 숫자 5000개, 그리고 무작위 0/1 레이블.
rng = np.random.default_rng(0)
X = rng.normal(size=(100, 5000))
y = rng.integers(0, 2, size=100)

# 틀린 방법: 특징 선택이 시험에 쓸 레이블까지 포함해 모든 레이블을 봅니다.
X_selected = SelectKBest(f_classif, k=20).fit_transform(X, y)
leaky = cross_val_score(LogisticRegression(max_iter=1000), X_selected, y, cv=5)
print(f"\nselection BEFORE cross-validation: {leaky.mean():.2f} ± {leaky.std():.2f}   <- leakage")

# 옳은 방법: 선택 단계를 모델의 일부로 두어, 매 겹 안에서 다시 맞춥니다.
pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000))
honest = cross_val_score(pipe, X, y, cv=5)
print(f"selection INSIDE each fold:        {honest.mean():.2f} ± {honest.std():.2f}   <- the truth")

# %%
# 교차검증도 잡음이 섞인 측정입니다. 실제 데이터를 무작위로 다르게 나눠 가며 반복하고
# 추정값이 움직이는 것을 봅니다.
Xc, yc = load_breast_cancer(return_X_y=True)
models = {"logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
          "decision tree": DecisionTreeClassifier(random_state=0)}
print("\n5-fold CV accuracy, repeated with 10 different shuffles:")
results = {}
for name, model in models.items():
    means = [cross_val_score(model, Xc, yc, cv=KFold(5, shuffle=True, random_state=s)).mean()
             for s in range(10)]
    results[name] = np.array(means)
    print(f"  {name:20} {np.mean(means):.3f}  (range {min(means):.3f} - {max(means):.3f})")

# %%
# 쌍을 맞춘 비교: 두 모델에 똑같은 10가지 섞기를 씁니다.
diff = results["logistic regression"] - results["decision tree"]
print(f"\nlogistic regression minus tree: {diff.mean():+.3f} on average, "
      f"positive in {(diff > 0).sum()} of 10 repeats")

# %%
# 해 보기: 잡음 특징의 수를 5000에서 50000으로 늘려 보세요. 누수가 있는 점수는 어떻게
# 되고, 왜 그럴까요? 누수는 여러 모습으로 나타납니다. 전체 데이터의 숫자로 크기를 맞추거나
# 빈칸을 채우는 일, 같은 환자가 훈련과 시험에 모두 들어가는 일, 시험 데이터로 설정을
# 고르는 일 등입니다. 규칙: 데이터에서 배우는 것은 모두 훈련 부분 안에서만 배워야 합니다.
