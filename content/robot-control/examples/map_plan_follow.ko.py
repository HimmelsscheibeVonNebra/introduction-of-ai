# 지도, 계획, 추종: 점유 격자 + A* + 순수 추종
# 이동 로봇이 스스로 어딘가로 가기 위해 거치는 세 단계입니다.
# (1) 지도 만들기: 시뮬레이션한 LiDAR 스캔으로 점유 격자를 만듭니다.
# (2) 계획: A*가 그 격자 위에서 벽을 피하는 최단 경로를 찾습니다.
# (3) 제어: 순수 추종 제어기가 로봇이 경로를 따라가도록 조향합니다.
# 스캔 위치는 주어져 있습니다. 지도 작성과 위치 추정을 함께 하는 것이 SLAM입니다.

# %%
import heapq

import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(0)
RES, SIZE = 0.2, 50                    # 칸 하나는 0.2 m, 50 x 50칸 = 10 m x 10 m 방

# 진짜 세계(True = 단단함). 로봇은 이 배열을 직접 보지 못합니다.
world = np.zeros((SIZE, SIZE), bool)
world[0, :] = world[-1, :] = world[:, 0] = world[:, -1] = True   # 바깥 벽
world[0:32, 16:18] = True              # 아래에서 올라오는 벽, 위쪽에 틈이 있음
world[18:50, 33:35] = True             # 위에서 내려오는 벽, 아래쪽에 틈이 있음
world[8:14, 24:29] = True              # 상자
world[36:42, 6:11] = True              # 또 하나의 상자


# 미터 단위 위치 (x, y)를 격자 칸 (행, 열)로 바꿉니다.
def cell(p):
    return int(p[1] / RES), int(p[0] / RES)


# %%
# 1. 시뮬레이션한 LiDAR로 지도 만들기: 빔 120개가 지나가는 칸(비어 있음)과
# 멈추는 칸(막혀 있음)에 투표를 더합니다.
N_BEAMS, MAX_RANGE = 120, 6.0
L_OCC, L_FREE = 0.85, -0.6             # 맞힘 / 지나감에 더하는 표
logodds = np.zeros((SIZE, SIZE))


# 진짜 세계를 통과하는 빔을 쏘고, 각 빔이 얼마나 갔는지 돌려줍니다.
def lidar(pose):
    out = []
    for a in np.linspace(-np.pi, np.pi, N_BEAMS, endpoint=False):
        r = 0.0
        while r < MAX_RANGE:
            r += RES / 2
            rr, cc = cell((pose[0] + r * np.cos(a), pose[1] + r * np.sin(a)))
            if not (0 <= rr < SIZE and 0 <= cc < SIZE) or world[rr, cc]:
                break
        out.append(min(r, MAX_RANGE) + rng.normal(0, 0.03))
    return np.array(out)


# 스캔 한 번의 표를 지도에 더합니다.
def integrate(pose, scan):
    for a, r in zip(np.linspace(-np.pi, np.pi, N_BEAMS, endpoint=False), scan):
        for d in np.arange(0, r - RES / 2, RES / 2):          # 빔을 따라 비어 있는 공간
            rr, cc = cell((pose[0] + d * np.cos(a), pose[1] + d * np.sin(a)))
            logodds[rr, cc] += L_FREE / 2                     # 칸당 두 번 표본을 뽑으므로 한 번에 반 표씩
        if r < MAX_RANGE:                                     # 빔이 무언가에 맞았습니다
            rr, cc = cell((pose[0] + r * np.cos(a), pose[1] + r * np.sin(a)))
            if 0 <= rr < SIZE and 0 <= cc < SIZE:
                logodds[rr, cc] += L_OCC
    np.clip(logodds, -5, 5, out=logodds)


scan_poses = [(1.5, 1.5), (1.5, 5.0), (1.5, 8.5), (5.0, 8.5), (4.5, 1.0), (8.5, 1.5), (8.5, 5.0), (8.5, 8.5), (5.0, 5.0)]
for p in scan_poses:
    integrate(p, lidar(p))

occupied = logodds > 0.5
free = logodds < -0.5
unknown = ~occupied & ~free
known = ~unknown
agree = (occupied == world)[known].mean()
print(f"map: {free.sum()} free, {occupied.sum()} occupied, {unknown.sum()} unknown cells "
      f"from {len(scan_poses)} scans")
print(f"cells the map has an opinion on that match the true world: {agree:.1%}")

# %%
# 2. A*로 계획하기. 먼저 장애물을 로봇 반지름만큼 뚱뚱하게 만들어서("팽창")
# 점 하나에 대해서만 계획해도 둥근 로봇 전체가
# 벽에서 떨어져 있게 합니다.
ROBOT_RADIUS = 0.3
blocked = occupied | unknown                       # 조심하기: 모르는 칸은 비어 있다고 보지 않습니다
k = int(np.ceil(ROBOT_RADIUS / RES))               # 0.3 m = 2칸
inflated = blocked.copy()
for dr in range(-k, k + 1):
    for dc in range(-k, k + 1):
        if dr * dr + dc * dc <= k * k:
            inflated |= np.roll(np.roll(blocked, dr, 0), dc, 1)
print(f"blocked cells: {blocked.sum()} before inflation, {inflated.sum()} after")


# A* 탐색(휴리스틱 탐색 장 참고): 항상 "지금까지의 비용 + 남은 직선 거리"가
# 가장 작은 칸을 먼저 펼칩니다.
def astar(start, goal, grid):
    moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, 2 ** 0.5), (1, -1, 2 ** 0.5), (-1, 1, 2 ** 0.5), (-1, -1, 2 ** 0.5)]
    h = lambda c: np.hypot(c[0] - goal[0], c[1] - goal[1])  # 직선 거리: 절대 과대 추정하지 않음
    frontier, came, g = [(h(start), start)], {start: None}, {start: 0.0}
    expanded = 0
    while frontier:
        _, cur = heapq.heappop(frontier)                  # 가장 유망한 칸
        expanded += 1
        if cur == goal:                                   # 목표에서 거꾸로 걸어가며 경로를 만듭니다
            path = []
            while cur:
                path.append(cur)
                cur = came[cur]
            return path[::-1], g[goal], expanded
        for dr, dc, cost in moves:
            nxt = (cur[0] + dr, cur[1] + dc)
            if grid[nxt]:
                continue
            ng = g[cur] + cost
            if ng < g.get(nxt, np.inf):                   # nxt에 더 짧게 가는 길을 찾았습니다
                g[nxt], came[nxt] = ng, cur
                heapq.heappush(frontier, (ng + h(nxt), nxt))
    return None, np.inf, expanded


START, GOAL = (1.0, 1.0), (9.0, 1.0)
path, length, expanded = astar(cell(START), cell(GOAL), inflated)
print(f"A*: path of {len(path)} cells, length {length * RES:.2f} m, {expanded} cells expanded "
      f"(straight-line distance {np.hypot(GOAL[0]-START[0], GOAL[1]-START[1]):.1f} m)")
waypoints = np.array([((c + 0.5) * RES, (r + 0.5) * RES) for r, c in path])

# %%
# 3. 순수 추종으로 경로 따라가기: 경로에서 LOOKAHEAD미터 앞의 점을 겨냥하고,
# 그 점에 닿는 원호를 따라 조향합니다. 초당 20번.
LOOKAHEAD, SPEED, DT = 0.5, 0.5, 0.05
pose = np.array([START[0], START[1], 0.0])               # x, y, 방향
trace, i = [pose.copy()], 0
for t in range(4000):
    if np.hypot(*(pose[:2] - waypoints[-1])) < 0.1:      # 목표에 충분히 가까움: 멈춥니다
        break
    while i < len(waypoints) - 1 and np.hypot(*(waypoints[i] - pose[:2])) < LOOKAHEAD:
        i += 1                                            # 목표점: 전방 주시 거리만큼 떨어진 첫 경로점
    dx, dy = waypoints[i] - pose[:2]
    alpha = np.arctan2(dy, dx) - pose[2]                  # 로봇에서 본 목표점의 각도
    curvature = 2 * np.sin(alpha) / max(np.hypot(dx, dy), 1e-6)
    w = np.clip(SPEED * curvature, -2.0, 2.0)             # 회전 속도, 바퀴가 낼 수 있는 만큼으로 제한
    v = SPEED * (1 + rng.normal(0, 0.05))                 # 모터는 완벽하지 않습니다
    pose = pose + DT * np.array([v * np.cos(pose[2]), v * np.sin(pose[2]), w])
    trace.append(pose.copy())
trace = np.array(trace)
dev = np.min(np.linalg.norm(trace[:, None, :2] - waypoints[None], axis=2), axis=1)
hits = sum(world[cell(p)] for p in trace[:, :2])
print(f"pure pursuit: reached the goal in {len(trace) * DT:.1f} s, "
      f"mean distance from the path {dev.mean() * 100:.1f} cm, max {dev.max() * 100:.1f} cm, "
      f"collisions with true walls: {hits}")

# %%
# 진짜 세계를 그리고, 이어서 계획한 경로와 실제로 달린 경로가 있는 지도를 그립니다.
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
ext = [0, SIZE * RES, 0, SIZE * RES]
axes[0].imshow(world, origin="lower", cmap="Greys", extent=ext)
axes[0].scatter(*np.array(scan_poses).T, c="tab:blue", marker="o", label="scan positions")
axes[0].set_title("True world")
axes[0].legend(loc="upper left", fontsize=8)
prob = 1 / (1 + np.exp(-logodds))                         # 표를 확률로 되돌립니다
axes[1].imshow(prob, origin="lower", cmap="Greys", vmin=0, vmax=1, extent=ext)
axes[1].plot(waypoints[:, 0], waypoints[:, 1], "b-", lw=2, label="A* path")
axes[1].plot(trace[:, 0], trace[:, 1], "r--", lw=1.5, label="pure pursuit")
axes[1].plot(*START, "go")
axes[1].plot(*GOAL, "r*", ms=12)
axes[1].set_title("Occupancy grid (grey = unknown) and route")
axes[1].legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig("map_plan_follow.png", dpi=100)  # script-only

# %%
# 해 보기: LOOKAHEAD를 0.2와 1.5로 바꿔 보세요. 어느 쪽이 흔들리고 어느 쪽이
# 벽 쪽 모퉁이를 가로지르나요? 그다음 ROBOT_RADIUS를 0.1로 바꾸면 로봇이
# 여전히 모든 벽에서 떨어져 있나요?
