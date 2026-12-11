# 아주 작은 시계열에서 손으로 하는 예측 기준선
# 숫자 열두 개입니다. 예를 들어 가게의 3년치 계절별 매출입니다
# (1년에 계절이 4개). 처음 두 해로 마지막 해를 예측합니다. 정직한 기준선
# 세 가지와 아주 작은 학습 모델을 쓰고, 각각의 오차를 잽니다.

# %%
import numpy as np

series = np.array([10, 14, 8, 20,      # 1년차: 봄, 여름, 가을, 겨울
                   12, 15, 10, 22,     # 2년차
                   14, 18, 11, 24])    # 3년차
period = 4                             # 무늬는 4단계마다 반복됩니다
train = series[:8]                     # 과거: 우리가 볼 수 있는 것
test = series[8:]                      # 미래: 우리가 맞히려는 것
print("train:", train, " test:", test)


# 평균 절대 오차(MAE): 부호를 무시한 실수 크기의 평균.
def mae(forecast, truth):
    return np.mean(np.abs(forecast - truth))


# %%
# 기준선 1, "단순 예측": 내일은 오늘과 같다. 마지막으로 아는 값을 반복합니다.
naive = np.full(4, train[-1])
print("naive forecast        :", naive)
print("  mistakes:", np.abs(naive - test), " MAE =", mae(naive, test))

# 기준선 2, "계절 단순 예측": 이번 계절은 작년 같은 계절과 같다.
seasonal_naive = train[-period:]
print("seasonal naive        :", seasonal_naive)
print("  mistakes:", np.abs(seasonal_naive - test), " MAE =", mae(seasonal_naive, test))

# 기준선 3, "이동 평균": 마지막으로 아는 값 4개의 평균을 반복합니다.
moving_average = np.full(4, train[-4:].mean())
print("moving average (last 4):", moving_average)
print("  mistakes:", np.abs(moving_average - test), " MAE =", mae(moving_average, test))

# %%
# 학습 모델, 선형 자기회귀: 4단계 전의 값으로 값을 예측합니다.
# 값 = a * (4단계 전의 값) + b. 학습용 짝에서 최소제곱법으로 a와 b를 찾습니다.
earlier = train[:-period]              # 10, 14, 8, 20
later = train[period:]                 # 12, 15, 10, 22
print("training pairs (earlier -> later):", [(int(e), int(l)) for e, l in zip(earlier, later)])
a, b = np.polyfit(earlier, later, 1)   # 짝들에 가장 잘 맞는 직선
print(f"learned: value = {a:.3f} * (value 4 steps earlier) + {b:.3f}")

# 학습한 직선으로 마지막으로 아는 해에서 시험 해를 예측합니다.
learned = a * seasonal_naive + b
print("learned forecast      :", learned.round(2))
print("  mistakes:", np.abs(learned - test).round(2), " MAE =", round(mae(learned, test), 3))

# %%
# 결과표.
print("\nmodel                  MAE")
for name, forecast in [("naive", naive), ("moving average", moving_average), ("seasonal naive", seasonal_naive), ("linear autoregression", learned)]:
    print(f"{name:<22} {mae(forecast, test):.3f}")

# %%
# 해 보기: 마지막 해의 겨울 매출이 10만큼 뛰도록(24 -> 34) 바꿔 보세요.
# 어떤 예측이 가장 크게 틀리나요? 그다음 4년차 데이터를 더하고
# 학습용 짝을 다시 살펴보세요.
