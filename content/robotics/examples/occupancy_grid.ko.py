# 지도 만들기: 점유 격자
# 로봇이 처음 보는 방을 돌아다니며 회전하는 거리 센서로 거리를 잽니다.
# 바닥을 작은 칸(셀)으로 나누고,
# 센서 빔마다 투표하게 합니다. "내가 지나온 칸은 비어 있다",
# "내가 멈춘 칸은 막혀 있다"고요. 지도를 두 번 만듭니다. 한 번은 로봇의
# 진짜 위치로, 한 번은 어긋나는 위치로 만들어서
# 지도 만들기와 위치 추정을 함께 풀어야 하는 이유(SLAM)를 봅니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(3)
RES, SIZE = 0.2, 50          # 칸 하나는 폭 0.2 m. 50 x 50칸 = 10 m x 10 m 방

# 진짜 세계: True는 "여기에 단단한 것이 있다"는 뜻입니다. 로봇은 이 배열을
# 보지 못하고 센서가 주는 거리만 받습니다.
world = np.zeros((SIZE, SIZE), dtype=bool)
world[0, :] = world[-1, :] = world[:, 0] = world[:, -1] = True    # 바깥 벽
world[25:27, 0:30] = True                                        # 왼쪽에서 뻗어 나온 안쪽 벽
world[8:14, 32:40] = True                                        # 상자
world[36:40, 12:16] = True                                       # 기둥


# 칸은 (행, 열)입니다. 행은 y에서, 열은 x에서 나옵니다.
def cell(x, y):
    return int(y / RES), int(x / RES)


# %%
# 센서: 빔 72개, 5도마다 하나. 각 빔은 무언가에 부딪히기까지 얼마나 갔는지를
# (최대 4 m) 약간의 잡음과 함께 보고합니다.
ANGLES = np.radians(np.arange(0, 360, 5))
MAX_RANGE = 4.0


def scan(x, y, heading):
    distances = []
    for a in ANGLES:
        r = 0.0
        while r < MAX_RANGE:
            r += RES / 2                                  # 빔을 따라 작은 걸음으로 걸어갑니다
            row, col = cell(x + r * np.cos(heading + a), y + r * np.sin(heading + a))
            if world[row, col]:
                break
        distances.append(min(r, MAX_RANGE) + rng.normal(0, 0.03))
    return np.array(distances)


# %%
# 로봇의 경로: 아래쪽을 따라, 오른쪽을 올라, 위쪽을 따라 되돌아옵니다.
corners = [(1.0, 1.0), (9.0, 1.0), (9.0, 9.0), (1.0, 9.0), (1.0, 6.0)]
true_poses = []
for (x0, y0), (x1, y1) in zip(corners[:-1], corners[1:]):
    heading = np.arctan2(y1 - y0, x1 - x0)
    n = int(round(np.hypot(x1 - x0, y1 - y0) / 0.5))      # 0.5 m마다 한 번 멈춤
    for k in range(n):
        true_poses.append((x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n, heading))
print("stops on the route:", len(true_poses))

# 바퀴를 믿을 때 로봇이 자기가 있다고 생각하는 위치: 0.5 m 걸음마다
# 방향 오차가 조금씩 더해져서(바퀴 하나가 약간 더 큼) 경로가 서서히 휩니다.
drift_poses = [true_poses[0]]
for (x0, y0, h0), (x1, y1, h1) in zip(true_poses[:-1], true_poses[1:]):
    bx, by, bh = drift_poses[-1]
    bh = bh + (h1 - h0) + 0.006 + rng.normal(0, 0.004)    # 시킨 만큼 돌고, 거기에 작은 오차를 더합니다
    step = np.hypot(x1 - x0, y1 - y0)
    drift_poses.append((bx + step * np.cos(bh), by + step * np.sin(bh), bh))
gap = np.hypot(true_poses[-1][0] - drift_poses[-1][0], true_poses[-1][1] - drift_poses[-1][1])
print(f"at the end, the wheel-based position is {gap:.2f} m away from the truth")

# %%
# 투표. hits는 "빔이 여기서 멈췄다"를, passes는 "빔이 여기를 지나갔다"를 셉니다.
# 맞힌 빔은 칸의 점수에 +0.85를, 지나간 빔은 -0.4를 더합니다(이 숫자들은
# 맞힘과 지나감의 로그 오즈입니다. 노트를 보세요).
L_HIT, L_PASS = 0.85, -0.4


def build_map(poses, scans):
    hits = np.zeros((SIZE, SIZE))
    passes = np.zeros((SIZE, SIZE))
    for (x, y, heading), distances in zip(poses, scans):
        for a, r in zip(ANGLES, distances):
            end = cell(x + r * np.cos(heading + a), y + r * np.sin(heading + a))
            passed = {cell(x + d * np.cos(heading + a), y + d * np.sin(heading + a))
                      for d in np.arange(0, r, RES / 2)} - {end}
            for row, col in passed:
                if 0 <= row < SIZE and 0 <= col < SIZE:
                    passes[row, col] += 1
            if r < MAX_RANGE and 0 <= end[0] < SIZE and 0 <= end[1] < SIZE:
                hits[end] += 1
    return hits, passes


scans = [scan(x, y, h) for x, y, h in true_poses]           # 센서가 실제로 잰 것
hits, passes = build_map(true_poses, scans)
score = L_HIT * hits + L_PASS * passes
probability = 1 / (1 + np.exp(-score))                    # 점수를 확률로 바꿉니다

# %%
# 칸 네 개를 한 단계씩: 벽, 빈 바닥, 상자의 가장자리(잡음 있는 빔들이
# 엇갈리는 곳), 상자 안쪽(어떤 빔도 닿지 못한 곳).
print("\ncell                  hits  passes   score  P(occupied)")
for name, (x, y) in [("inner wall", (5.9, 5.3)), ("open floor", (4.1, 3.1)),
                     ("edge of the box", (7.1, 2.9)), ("inside the box", (7.1, 2.1))]:
    rc = cell(x, y)
    print(f"{name:16} {str(rc):>8} {hits[rc]:4.0f} {passes[rc]:6.0f} {score[rc]:7.2f}  {probability[rc]:9.3f}")


# %%
# 각 지도는 얼마나 좋은가요? 지도가 의견을 가진 칸을 셉니다.
def report(name, score):
    occupied, free = score > 0.5, score < -0.5
    known = occupied | free
    agree = (occupied == world)[known].mean()
    print(f"{name:26} occupied {occupied.sum():4d}, free {free.sum():4d}, unknown {(~known).sum():4d}, "
          f"matches the true world: {agree:.1%}")


print()
report("map from true positions", score)
drift_hits, drift_passes = build_map(drift_poses, scans)  # 같은 스캔을 잘못된 위치에서 그렸습니다
drift_score = L_HIT * drift_hits + L_PASS * drift_passes
report("map from drifting positions", drift_score)

# %%
# 진짜 세계와 두 지도를 그립니다(검정 = 막힘, 흰색 = 비어 있음, 회색 = 모름).
fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
ext = [0, SIZE * RES, 0, SIZE * RES]
tx, ty, _ = np.array(true_poses).T
dx, dy, _ = np.array(drift_poses).T
axes[0].imshow(world, origin="lower", cmap="Greys", extent=ext)
axes[0].plot(tx, ty, "b.-", ms=4, label="route")
axes[0].set_title("True world (never seen)")
axes[1].imshow(1 / (1 + np.exp(-score)), origin="lower", cmap="Greys", vmin=0, vmax=1, extent=ext)
axes[1].plot(tx, ty, "b.", ms=3)
axes[1].set_title("Map from true positions")
axes[2].imshow(1 / (1 + np.exp(-drift_score)), origin="lower", cmap="Greys", vmin=0, vmax=1, extent=ext)
axes[2].plot(dx, dy, "r.", ms=3, label="where the robot thinks it was")
axes[2].plot(tx, ty, "b.", ms=2, alpha=0.4, label="where it really was")
axes[2].set_title("Map from drifting positions")
axes[2].legend(loc="lower left", fontsize=7)
axes[0].legend(loc="lower left", fontsize=7)
fig.tight_layout()
fig.savefig("occupancy_grid.png", dpi=100)  # script-only

# %%
# 해 보기: 어긋남을 크게(0.006 -> 0.02) 또는 작게(0.001) 해 보세요. 두 번째
# 지도는 얼마나 빨리 무너지나요? 그다음 L_PASS를 -0.1로 바꾸면 빈 칸들에
# 무슨 일이 생기고, 왜 그럴까요?
