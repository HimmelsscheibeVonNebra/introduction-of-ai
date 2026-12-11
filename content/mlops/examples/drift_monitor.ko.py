# 드리프트 감시
# 모델을 작년 데이터로 학습해서 배포했습니다. 달이 갈수록 들어오는 데이터가 바뀌고(데이터 드리프트),
# 나중에는 입력과 정답 사이의 관계도 바뀝니다(개념 드리프트). 정답(레이블)은 늦게 도착하므로
# 입력은 모집단 안정성 지수(PSI)와 콜모고로프–스미르노프(KS) 검정으로 지켜보고,
# 레이블이 올 때마다 정확도도 확인합니다.

# %%
import numpy as np
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression

# %%
# PSI를 작은 예로 손계산합니다. 특징을 구간(bin) 3개로 나누고, 각 구간에 든 데이터의 비율을
# 학습할 때("expected")와 지금("actual")으로 비교합니다.
expected = [0.5, 0.3, 0.2]
actual = [0.3, 0.3, 0.4]

# 구간마다 (지금 비율 - 처음 비율) * ln(지금 비율 / 처음 비율)을 계산합니다.
# 비율이 안 변했으면 항은 0이고, 변했으면 양수입니다. PSI는 이 항들의 합입니다.
psi_by_hand = 0.0
for e, a in zip(expected, actual):
    term = (a - e) * np.log(a / e)
    print(f"  expected {e:.1f}  actual {a:.1f}  term {term:.4f}")
    psi_by_hand = psi_by_hand + term
print("PSI by hand:", round(psi_by_hand, 4), " (between 0.1 and 0.25 means: watch)")

# %%
# 같은 아이디어를, 실제 특징을 구간으로 나누는 재사용 가능한 함수로 만듭니다.
# 구간 경계는 학습 데이터에서 정하므로 구간마다 데이터의 약 10%가 들어갑니다.
# 아주 작은 1e-6은 구간이 비었을 때 0으로 나누는 일을 막습니다.
# 경험 법칙: 0.1 미만이면 안정, 0.1~0.25면 주시, 0.25 초과면 조치.
def psi(expected, actual, bins=10):
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected) + 1e-6
    a = np.histogram(actual, edges)[0] / len(actual) + 1e-6
    return float(np.sum((a - e) * np.log(a / e)))


# %%
# 관찰할 가상의 세계입니다. 매달 고객 n명이 오고, 고객마다 특징 x0, x1이 있습니다.
# 정답(레이블 0 또는 1)은 주로 x1이 정합니다.
#   shift   x0의 보통 값을 옮깁니다(데이터 드리프트)
#   concept x1이 정답을 정하는 힘을 약하게 합니다(개념 드리프트)
rng = np.random.default_rng(0)


def make_month(n, shift=0.0, concept=0.0):
    x0 = rng.normal(50 + shift, 10, n)
    x1 = rng.normal(0, 1, n)
    logit = 0.05 * (x0 - 50) + (2.0 - concept) * x1
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return np.column_stack([x0, x1]), y


# %%
# 0번째 달: 기준 데이터를 모으고 모델을 학습한 뒤, 배포 때의 점수를 기억해 둡니다.
X_ref, y_ref = make_month(5000)
model = LogisticRegression().fit(X_ref, y_ref)
print(f"accuracy at deployment: {model.score(X_ref, y_ref):.3f}\n")

# %%
# 열두 달입니다. 3번째 달부터 x0가 위로 움직이고(매달 3씩, 최대 +15),
# 8번째 달부터 개념이 뒤집힙니다(concept=4.0은 x1의 효과를 반대로 만듭니다).
# 매달 두 특징의 PSI, KS 검정의 p값(p가 아주 작으면 "다르다"), 정확도를 구하고,
# 간단한 규칙으로 취할 행동을 정합니다.
schedule = [(m, 3.0 * min(max(0, m - 2), 5), 4.0 if m >= 8 else 0.0) for m in range(1, 13)]
print("month  PSI(x0)  KS p(x0)  PSI(x1)  accuracy  action")
for month, shift, concept in schedule:
    X, y = make_month(2000, shift, concept)
    p0 = psi(X_ref[:, 0], X[:, 0])
    p1 = psi(X_ref[:, 1], X[:, 1])
    ks_p = ks_2samp(X_ref[:, 0], X[:, 0]).pvalue
    acc = model.score(X, y)
    if acc < 0.70:
        action = "accuracy alarm: retrain"
    elif p0 > 0.25:
        action = "input drift: investigate"
    elif p0 > 0.1:
        action = "watch"
    else:
        action = ""
    print(f"{month:>5}  {p0:7.3f}  {ks_p:8.3f}  {p1:7.3f}  {acc:8.3f}  {action}")

# %%
# 3~7번째 달: 특징 x0가 움직입니다. PSI가 오르고 KS 검정도 이동을 알리지만
# 정확도는 거의 그대로입니다. 모델이 x0를 거의 쓰지 않기 때문입니다. 입력 드리프트는
# 경고일 뿐 고장의 증거가 아닙니다. 8번째 달부터는 개념이 바뀝니다. 입력은 전과
# 똑같아 보이는데(PSI 그대로) 정확도는 무너집니다.
# 레이블이 붙은 데이터만 이를 알려 줍니다.
# 해 보기: 8번째 달 데이터로 다시 학습하고 9~12번째 달을 다시 실행해 보세요.
