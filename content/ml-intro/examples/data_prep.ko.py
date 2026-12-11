# 지저분한 표에서 모델이 쓸 수 있는 숫자로
# 실제 데이터에는 빈 값이 있고, 숫자 대신 글자가 있고, 열마다 크기(스케일)가 아주 다릅니다.
# 문제를 먼저 손으로 하나씩 고친 다음, scikit-learn의 Pipeline이 같은 단계를
# 학습용 행에서만 배워서 대신 하게 합니다.

# %%
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 지어낸 표: 학생 300명과, 각자 과목을 통과했는지.
# (gamma, uniform, normal은 원하는 모양으로 난수를 뽑는 방법일 뿐이니 자세한 내용은
# 몰라도 됩니다. 씨앗 1을 고정했으므로 실행할 때마다 같은 표가 나옵니다.)
rng = np.random.default_rng(1)
n = 300
df = pd.DataFrame({
    "study_hours": rng.gamma(4, 2.5, n).round(1),        # 주당 공부 시간, 대략 0-40
    "attendance": rng.uniform(0.4, 1.0, n).round(2),     # 출석한 수업의 비율
    "major": rng.choice(["CS", "EE", "Business", "Design"], n),
    "prior_gpa": rng.normal(3.2, 0.4, n).clip(0, 4.5).round(2),
})
# 통과 여부는 열 값에 (약간의 운을 더해) 달려 있습니다. 그래서 모델이 배울
# 진짜 패턴이 있습니다.
score = 0.25 * df.study_hours + 4 * df.attendance + 1.2 * (df.prior_gpa - 3) - 6.5
df["passed"] = (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int)
# 실제 표가 망가지는 방식으로 표를 망가뜨립니다: 몇몇 칸을 비웁니다.
df.loc[rng.choice(n, 25, replace=False), "study_hours"] = np.nan
df.loc[rng.choice(n, 10, replace=False), "major"] = np.nan

print(df.head(8))
print("\nmissing values per column:\n", df.isna().sum())
print("\nclass balance (0 = failed, 1 = passed):", df.passed.value_counts().to_dict())

# %%
# 어떤 통계를 보기 전에 먼저 나눕니다. 테스트 행은 건드리지 않고 그대로 둡니다.
X = df.drop(columns="passed")
y = df["passed"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y)
print(f"train {len(X_train)} rows, test {len(X_test)} rows")

# %%
# 고치기 1, 손으로: 빈 study_hours를 학습용 행의 중앙값으로 채웁니다.
median_hours = X_train["study_hours"].median()
print("median study hours (training rows):", median_hours)
hours_filled = X_train["study_hours"].fillna(median_hours)

# 고치기 2, 손으로: 표준화 = (값 - 평균) / 표준편차.
mean_hours = hours_filled.mean()
sd_hours = np.std(hours_filled)
print(f"mean {mean_hours:.2f}, standard deviation {sd_hours:.2f}")
first = X_train.iloc[0]
print(f"first training row: {first['study_hours']} hours -> standardised {(first['study_hours'] - mean_hours) / sd_hours:.2f}")

# 고치기 3, 손으로: 원-핫 인코딩은 글자가 든 열 하나를 0/1 열 여러 개로 바꿉니다.
# 가능한 글자마다 열이 하나씩 생깁니다.
print(pd.get_dummies(pd.Series(["CS", "EE", "Business", "Design", "CS"]), dtype=int))

# %%
# 같은 단계를 Pipeline 하나로. fit()은 중앙값, 평균, 표준편차, 범주를 학습용 행에서만
# 배웁니다.
numeric = ["study_hours", "attendance", "prior_gpa"]
categorical = ["major"]
prepare = ColumnTransformer([
    ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), numeric),
    ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
])
model = Pipeline([("prepare", prepare), ("classify", LogisticRegression())])
model.fit(X_train, y_train)

print("model inputs after preparation:", list(model.named_steps["prepare"].get_feature_names_out()))
print("first training row before:", X_train.iloc[0].to_dict())
print("first training row after: ", model.named_steps["prepare"].transform(X_train.iloc[:1]).round(2)[0])

# %%
# 모델이 쓸 만할까요? "항상 탈락"이라고 답하는 기준선과 비교해 봅니다.
baseline = (y_test == 0).mean()
print(f"baseline (always 'failed'): {baseline:.3f}")
print(f"model test accuracy:        {model.score(X_test, y_test):.3f}")

# %%
# 해 보기: 원-핫 단계를 숫자(CS = 1, EE = 2, ...)로 바꿔 보세요. 여기서는 정확도가
# 바뀌나요? 다른 데이터에서는 왜 문제가 될 수 있을까요?
