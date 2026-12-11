# 복도의 로봇: 두 추측 섞기
# 로봇이 곧은 복도를 달립니다. 자기 위치를 알 방법이 두 가지 있습니다.
# 바퀴가 말하는 이동 거리를 더하는 방법(매끄럽지만 서서히 어긋남)과
# 거리 센서(어긋나지는 않지만 읽을 때마다 튐)입니다. 칼만 필터는 둘을 섞되,
# 각각이 얼마나 불확실한지에 따라 믿는 정도를 정합니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(1)   # 시드 고정: 실행할 때마다 같은 "무작위" 숫자

STEPS = 50             # 로봇은 약 1 m씩 50걸음 달립니다
FLOOR_NOISE = 0.05     # 실제 걸음은 조금씩 다릅니다(울퉁불퉁한 바닥). 약 5 cm
WHEEL_NOISE = 0.05     # 바퀴 계수기는 걸음마다 약 5 cm 틀리고...
WHEEL_BIAS = 0.03      # ...언제나 3 cm 더 셉니다(닳은 바퀴)
SENSOR_NOISE = 0.5     # 거리 읽기값 하나는 약 50 cm 틀립니다

# %%
# 세계를 시뮬레이션합니다. 로봇은 true_pos를 보지 못하고, 두 가지 읽기값 흐름만
# 받습니다. 바퀴가 보고하는 값과 센서가 읽는 값입니다.
true_pos = []
wheels = []    # 바퀴에 따른 걸음마다의 이동 거리
sensor = []    # 걸음마다 거리 센서가 읽은 위치
position = 0.0
for step in range(STEPS):
    real_step = 1.0 + rng.normal(0, FLOOR_NOISE)
    position = position + real_step
    true_pos.append(position)
    wheels.append(real_step + WHEEL_BIAS + rng.normal(0, WHEEL_NOISE))
    sensor.append(position + rng.normal(0, SENSOR_NOISE))

# 추측 1, 추측 항법: 바퀴 읽기값을 그냥 더합니다.
dead_reckoning = np.cumsum(wheels)

# %%
# 추측 2, 칼만 필터. 숫자 두 개를 가지고 있습니다. 위치의 최선 추정과
# 그 추정이 얼마나 불확실한지("분산", 보통 오차의 제곱)입니다.
# 걸음마다 두 부분이 있습니다.
#   예측: 바퀴가 말하는 만큼 움직입니다. 불확실성이 커집니다
#   갱신: 센서 읽기값을 섞습니다. 불확실성이 줄어듭니다
MOVE_SIGMA = 0.1       # 바퀴 읽기값 하나가 틀릴 수 있다고 보는 정도(m)
estimate, variance = 0.0, 0.0   # 로봇은 출발 위치를 정확히 압니다
kalman, kalman_sigma = [], []

print("step  wheels  predicted (±)  sensor  trust K  estimate (±)   true")
for step in range(STEPS):
    # 예측
    predicted = estimate + wheels[step]
    predicted_var = variance + MOVE_SIGMA ** 2
    # 갱신: K는 이번에 센서를 얼마나 믿는지입니다(0 = 전혀, 1 = 완전히)
    K = predicted_var / (predicted_var + SENSOR_NOISE ** 2)
    estimate = predicted + K * (sensor[step] - predicted)
    variance = (1 - K) * predicted_var
    kalman.append(estimate)
    kalman_sigma.append(np.sqrt(variance))
    if step < 5 or step == STEPS - 1:
        print(f"{step + 1:>4}  {wheels[step]:6.2f}  {predicted:6.2f} ({np.sqrt(predicted_var):.2f})"
              f"  {sensor[step]:6.2f}  {K:7.2f}  {estimate:6.2f} ({np.sqrt(variance):.2f})  {true_pos[step]:6.2f}")
    elif step == 5:
        print("   …")

# %%
# 각 추측이 평균적으로, 그리고 마지막에 얼마나 틀렸나요?
true_pos = np.array(true_pos)
for name, guess in [("dead reckoning", dead_reckoning), ("sensor alone", np.array(sensor)),
                    ("Kalman filter", np.array(kalman))]:
    error = np.abs(guess - true_pos)
    print(f"{name:15} mean error {error.mean():.2f} m, final error {error[-1]:.2f} m")

# %%
# 추측을 그립니다. 위: 마지막 15걸음 확대(50 m 전체로는 선들이 겹칩니다).
# 아래: 걸음마다 각 추측의 오차입니다.
steps = np.arange(1, STEPS + 1)
kalman = np.array(kalman)
kalman_sigma = np.array(kalman_sigma)
last = steps > STEPS - 15
fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 6.5))
top.plot(steps[last], true_pos[last], "k-", lw=2, label="true position")
top.plot(steps[last], np.array(sensor)[last], "o", color="tab:orange", label="sensor readings")
top.plot(steps[last], dead_reckoning[last], "r--", label="dead reckoning (wheels only)")
top.plot(steps[last], kalman[last], "b-", label="Kalman filter")
top.fill_between(steps[last], (kalman - kalman_sigma)[last], (kalman + kalman_sigma)[last],
                 color="tab:blue", alpha=0.15, label="Kalman ± its uncertainty")
top.set_ylabel("position (m)")
top.set_title("Close-up of the last 15 steps")
top.legend(fontsize=8)
bottom.plot(steps, np.abs(np.array(sensor) - true_pos), ".", color="tab:orange", label="sensor alone")
bottom.plot(steps, np.abs(dead_reckoning - true_pos), "r--", label="dead reckoning")
bottom.plot(steps, np.abs(kalman - true_pos), "b-", label="Kalman filter")
bottom.set_xlabel("step")
bottom.set_ylabel("error (m)")
bottom.set_title("How far off each guess is")
bottom.legend(fontsize=8)
fig.tight_layout()
fig.savefig("kalman_1d.png", dpi=100)  # script-only

# %%
# 해 보기: SENSOR_NOISE를 0.1(아주 좋은 센서)이나 2.0(나쁜 센서)으로 바꾸고
# 믿는 정도 K를 지켜보세요. 그다음 WHEEL_BIAS를 0으로 바꾸면 어느 추측이 가장 좋아질까요?
