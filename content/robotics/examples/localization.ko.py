# 나는 어디에 있는가? 추측 항법, 칼만 필터, 파티클 필터
# 바퀴 달린 로봇이 10 m x 10 m 방을 두 바퀴 돕니다. 바퀴 읽기값(주행 거리계)에는
# 잡음이 있어서, 움직임을 그냥 더해 가면 진짜 위치에서 점점 벗어납니다.
# 로봇은 네 모서리에 있는 비콘까지의 거리도 잴 수 있습니다.
# 두 필터는 두 정보를 합칩니다. 바퀴로 예측하고 비콘으로 바로잡아서
# 진짜 경로 가까이에 머뭅니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(0)
BEACONS = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])   # 각 모서리 비콘의 (x, y) 위치
DT, STEPS = 0.1, 1040                      # 0.1초마다 한 번 읽기, 104초(두 바퀴) 동안
ODO_NOISE = np.array([0.05, 0.05])         # 바퀴 오차: 속도(m/s)와 회전 속도(rad/s)
RANGE_NOISE = 0.3                          # 비콘 거리 하나의 오차(m)


# 자세는 (x, y, 방향)입니다. move()는 속도 v로 앞으로 가면서 회전 속도 w로
# 한 시간 단계 동안 돕니다. 방향이 "앞"이 어느 쪽인지를 정합니다.
def move(pose, v, w):
    x, y, heading = pose
    return np.array([x + v * DT * np.cos(heading), y + v * DT * np.sin(heading), heading + w * DT])


# 한 위치에서 네 비콘까지의 거리(피타고라스).
def ranges(pose):
    return np.linalg.norm(BEACONS - pose[:2], axis=1)


# %%
# 진짜 값과 로봇의 센서가 보고하는 값을 시뮬레이션합니다.
true = [np.array([2.0, 1.5, 0.0])]         # x=2, y=1.5에서 x 방향을 보며 출발
odometry, measurements = [], []
for t in range(STEPS):
    v, w = 0.5, (np.pi / 6 if t % 130 >= 100 else 0.0)   # 10초 직진한 뒤 3초 동안 90도 회전
    true.append(move(true[-1], v, w))
    odometry.append((v + rng.normal(0, ODO_NOISE[0]) + 0.01,   # + 0.01: 바퀴는 조금 더 많이 세기도 합니다
                     w + rng.normal(0, ODO_NOISE[1])))
    measurements.append(ranges(true[-1]) + rng.normal(0, RANGE_NOISE, 4))
true = np.array(true)
speed, turn = odometry[0]
print(f"first wheel reading: speed {speed:.3f} m/s, turning {turn:.3f} rad/s (truth: 0.5 and 0)")
print("first beacon distances, measured:", np.round(measurements[0], 2))
print("first beacon distances, true:    ", np.round(ranges(true[1]), 2))

# 추측 항법: 바퀴만 믿습니다.
dr = [true[0].copy()]
for v, w in odometry:
    dr.append(move(dr[-1], v, w))
dr = np.array(dr)

# %%
# 확장 칼만 필터(EKF): kalman_1d.py의 2차원 버전입니다. 믿음은
# 최선의 추측 mu = (x, y, 방향)와 불확실성을 담은 3 x 3 표 P입니다.
mu, P = true[0].copy(), np.diag([0.01, 0.01, 0.01])
Q_motion = np.diag([0.05, 0.05, 0.02]) ** 2   # 한 번 움직일 때 늘어나는 불확실성의 크기
R = np.eye(4) * RANGE_NOISE ** 2              # 각 비콘 거리가 얼마나 불확실한지
ekf = [mu.copy()]
for (v, w), z in zip(odometry, measurements):
    # 예측: 바퀴로 추측을 옮깁니다. 불확실성이 커집니다
    heading = mu[2]
    F = np.array([[1, 0, -v * DT * np.sin(heading)], [0, 1, v * DT * np.cos(heading)], [0, 0, 1]])
    mu = move(mu, v, w)
    P = F @ P @ F.T + Q_motion
    # 갱신: 예상한 거리와 실제로 잰 거리를 비교합니다
    expected = ranges(mu)
    H = np.zeros((4, 3))
    H[:, :2] = (mu[:2] - BEACONS) / expected[:, None]   # 조금 움직이면 각 거리가 얼마나 바뀌는지
    K = P @ H.T @ np.linalg.inv(H @ P @ H.T + R)        # 믿는 정도. 이제 숫자 하나가 아니라 표입니다
    mu = mu + K @ (z - expected)
    P = (np.eye(3) - K @ H) @ P
    ekf.append(mu.copy())
ekf = np.array(ekf)

# %%
# 파티클 필터: 믿음은 추측 500개("파티클")의 구름입니다.
N = 500
particles = true[0] + rng.normal(0, 0.1, (N, 3))
pf = [particles.mean(0)]
for (v, w), z in zip(odometry, measurements):
    # 예측: 모든 파티클이 바퀴 읽기값에 자기만의 무작위 오차를 더해 움직입니다
    vs = v + rng.normal(0, ODO_NOISE[0] * 2, N)
    ws = w + rng.normal(0, ODO_NOISE[1] * 2, N)
    particles = np.column_stack([particles[:, 0] + vs * DT * np.cos(particles[:, 2]),
                                 particles[:, 1] + vs * DT * np.sin(particles[:, 2]),
                                 particles[:, 2] + ws * DT])
    # 갱신: 비콘 거리가 측정값과 잘 맞는 파티클은 높은 가중치를 받습니다
    d = np.linalg.norm(particles[:, None, :2] - BEACONS[None], axis=2)
    logw = -0.5 * (((d - z) / RANGE_NOISE) ** 2).sum(1)
    weights = np.exp(logw - logw.max())
    weights /= weights.sum()
    pf.append(weights @ particles)                    # 추정값: 가중 평균 파티클
    # 재표본추출: 좋은 파티클을 우대해서 새 파티클 500개를 뽑습니다
    idx = rng.choice(N, N, p=weights)
    particles = particles[idx]
pf = np.array(pf)

# %%
# 세 추정을 진짜 값과 비교합니다.
def err(path):
    return np.linalg.norm(path[:, :2] - true[:, :2], axis=1)


for name, path in [("dead reckoning", dr), ("Kalman filter (EKF)", ekf), ("particle filter", pf)]:
    e = err(path)
    print(f"{name:20}: mean error {e.mean():.2f} m, final error {e[-1]:.2f} m")
print(f"(each beacon distance alone has an error of about {RANGE_NOISE} m)")

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.5))
a.plot(true[:, 0], true[:, 1], "k-", lw=2, label="true path")
a.plot(dr[:, 0], dr[:, 1], "r--", label="dead reckoning")
a.plot(ekf[:, 0], ekf[:, 1], "b-", lw=1, label="Kalman filter")
a.plot(pf[:, 0], pf[:, 1], "g-", lw=1, label="particle filter")
a.scatter(BEACONS[:, 0], BEACONS[:, 1], marker="^", s=80, c="orange", label="beacons")
a.set_aspect("equal")
a.legend(fontsize=8)
a.set_title("Paths")
t = np.arange(STEPS + 1) * DT
b.plot(t, err(dr), "r--", label="dead reckoning")
b.plot(t, err(ekf), "b-", label="Kalman filter")
b.plot(t, err(pf), "g-", label="particle filter")
b.set_xlabel("time (s)")
b.set_ylabel("position error (m)")
b.legend()
b.set_title("Error over time")
fig.tight_layout()
fig.savefig("localization.png", dpi=100)  # script-only

# %%
# 해 보기: RANGE_NOISE를 2.0으로 바꾸거나 비콘을 하나만 남기세요. 어느 필터가 버티나요?
# 그다음 파티클을 방 전체에 퍼뜨려 시작해 보세요(로봇이 자기 위치를 모릅니다).
# 파티클 필터가 그래도 로봇을 찾아낼까요?
