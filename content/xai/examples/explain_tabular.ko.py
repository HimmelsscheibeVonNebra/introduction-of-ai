# 블랙박스 대출 모델 설명하기
# 그래디언트 부스팅 모델이 (지어낸) 대출이 상환될지 예측합니다. 모델에게 네 가지를
# 묻고, 질문마다 다른 도구를 씁니다.
#   전체적으로 어떤 특징이 중요한가?        -> 순열 중요도
#   왜 바로 이 예측이 나왔나?              -> 섀플리 값
#   특징 하나에 따라 출력이 어떻게 움직이나? -> 부분 의존도
#   무엇이 바뀌어야 결과가 달라지나?        -> 반사실 설명
# 마지막으로 중요도 순위가 우리를 속이는 경우를 만들어 봅니다.

# %%
from itertools import permutations

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

# 지어낸 대출 신청자들. 1 = 갚음. 숨은 규칙은 나이를 쓰지 않습니다.
rng = np.random.default_rng(0)
n = 4000
FEATURES = ["income", "debt_ratio", "years_employed", "late_payments", "age"]
income = rng.normal(50, 15, n).clip(10, 120)     # 소득, 연 천 단위
debt_ratio = rng.beta(2, 5, n)                   # 소득 중 빚 갚는 데 쓰는 비율, 0과 1 사이
years = rng.exponential(5, n).clip(0, 40)        # 지금 직장에 다닌 햇수
late = rng.poisson(0.7, n)                       # 과거에 연체한 횟수
age = rng.normal(40, 12, n).clip(20, 75)
X = np.column_stack([income, debt_ratio, years, late, age])
logit = 0.04 * (income - 50) - 4.0 * (debt_ratio - 0.3) + 0.08 * years - 0.9 * late + 0.6
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

# 블랙박스: 작은 결정 트리 100개를 더한 모델.
model = GradientBoostingClassifier(random_state=0).fit(X_train, y_train)
print(f"test accuracy {model.score(X_test, y_test):.3f}")

# %%
# 1. 순열 중요도 (전역 설명).
# 열 하나를 뒤섞어 각 행과 맞지 않게 만들고, 정확도가 얼마나 떨어지는지 잽니다.
# 많이 떨어지면 모델이 그 특징에 기대고 있다는 뜻입니다.
def permutation_importance(model, X, y, repeats=10, seed=0):
    r = np.random.default_rng(seed)
    base = model.score(X, y)
    drops = []
    for j in range(X.shape[1]):
        d = []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[:, j] = r.permutation(Xp[:, j])
            d.append(base - model.score(Xp, y))
        drops.append(np.mean(d))
    return np.array(drops)


imp = permutation_importance(model, X_test, y_test)
print("permutation importance (accuracy drop when the column is shuffled):")
for j in np.argsort(-imp):
    print(f"  {FEATURES[j]:15} {imp[j]:+.3f}")

# %%
# 2. 신청자 한 명에 대한 섀플리 값 (국소 설명).
# 이 신청자의 특징을 모델에게 하나씩 공개하면서 평균 예측이 어떻게 움직이는지
# 지켜본다고 상상해 보세요. 한 특징의 섀플리 값은 그 특징이 예측을 움직인 양을,
# 공개하는 모든 순서에 대해 평균한 것입니다.
# 아직 공개하지 않은 특징은 배경 신청자 200명의 값으로 채웁니다. 그래서 "공개
# 안 함"은 "평범한 신청자와 같음"이라는 뜻이 됩니다.
background = X_train[rng.choice(len(X_train), 200, replace=False)]
x = X_test[np.argmin(model.predict_proba(X_test)[:, 1])]     # 모델이 가장 믿지 않는 신청자
print("applicant: " + ", ".join(f"{f}={v:.2f}" for f, v in zip(FEATURES, x)))

cache = {}                                       # 답을 기억해 두어 같은 묶음을 한 번만 계산합니다


def value(revealed):
    # revealed에 든 특징은 이 신청자의 값을, 나머지 특징은 배경 신청자들의 값을
    # 쓸 때의 평균 P(상환).
    key = tuple(sorted(revealed))
    if key not in cache:
        Z = background.copy()
        Z[:, list(key)] = x[list(key)]
        cache[key] = model.predict_proba(Z)[:, 1].mean()
    return cache[key]


phi = np.zeros(len(FEATURES))
orders = list(permutations(range(len(FEATURES))))           # 특징 5개의 모든 순서
for order in orders:
    revealed = []
    for j in order:
        before = value(revealed)
        revealed.append(j)
        phi[j] += value(revealed) - before                   # j를 공개했을 때 예측이 움직인 양
phi = phi / len(orders)

base = value([])
pred = model.predict_proba(x[None])[0, 1]
print(f"{len(orders)} orders, {len(cache)} different groups of features asked")
print(f"average prediction {base:.3f}  ->  this applicant {pred:.3f}")
for j in np.argsort(phi):
    print(f"  {FEATURES[j]:15} {phi[j]:+.3f}")
print(f"sum of Shapley values {phi.sum():+.3f} = prediction - average {pred - base:+.3f}")

# %%
# 3. 부분 의존도: 테스트 신청자 모두에게 똑같은 연체 횟수를 주고, 평균 예측이
# 어떻게 움직이는지 봅니다.
print("partial dependence of P(repaid) on late_payments:")
for v in range(0, 5):
    Z = X_test.copy()
    Z[:, 3] = v
    print(f"  late_payments={v}: {model.predict_proba(Z)[:, 1].mean():.3f}")

# %%
# 4. 반사실 설명: 결정을 "승인"(P >= 0.5)으로 뒤집는 가장 작은 변화. 우리의
# 단순한 탐색은 먼저 연체를 없애고, 그다음 부채 비율을 0.05씩 낮춥니다.
cf = x.copy()
steps = []
while model.predict_proba(cf[None])[0, 1] < 0.5:
    if cf[3] > 0:
        cf[3] -= 1
        steps.append("one fewer late payment")
    elif cf[1] > 0.05:
        cf[1] -= 0.05
        steps.append("debt ratio -0.05")
    else:
        break
print(f"counterfactual: {len(steps)} changes -> P(repaid) {model.predict_proba(cf[None])[0, 1]:.3f}")
print("  " + "; ".join(f"{s} x{steps.count(s)}" for s in dict.fromkeys(steps)))

# %%
# 5. 중요도가 우리를 속일 때: 소득의 거의 복사본("salary_band", 상관 약 0.98)을
# 추가하고 다시 학습합니다. 모델은 둘 중 아무거나 쓸 수 있으므로 하나만 뒤섞어도
# 손해가 적습니다. 그 안의 정보는 중요한데도 둘 다 중요하지 않아 보입니다.
X2 = np.column_stack([X, income + rng.normal(0, 3, n)])
idx_train, idx_test = train_test_split(np.arange(n), test_size=0.3, random_state=0)   # 앞과 같은 분할
X2_train, X2_test = X2[idx_train], X2[idx_test]
m2 = GradientBoostingClassifier(random_state=0).fit(X2_train, y[idx_train])
imp2 = permutation_importance(m2, X2_test, y[idx_test])
print(f"with a correlated copy (correlation {np.corrcoef(income, X2[:, 5])[0, 1]:.2f}):")
print(f"  income                   {imp2[0]:+.3f}")
print(f"  salary_band              {imp2[5]:+.3f}")
print(f"  income (alone, before)   {imp[0]:+.3f}")

# %%
# 도구마다 좁은 질문 하나에 답합니다. 순열 중요도는 세상이 아니라 바로 이 모델과
# 이 데이터에 관한 것이고, 상관된 특징이 있으면 예측하기 어렵게 쪼개집니다. 섀플리
# 값은 정확히 (예측 − 평균)으로 더해지지만 배경 표본에 따라 달라집니다. 반사실
# 설명은 쓸모 있는 조언입니다. 사람이 바꿀 수 없는 것을 요구하지 않는다면요.
# 해 보기: 모델이 승인하는 신청자의 섀플리 값을 계산하고, 반사실 탐색이 나이도
# 바꿀 수 있게 해 보세요. "나이를 더 먹으세요"는 받아들일 수 있는 설명인가요?
