# 실행 감시와 재계획
# 배달 로봇이 A*로 경로를 계획하고, 한 걸음씩 실행합니다. 세계가 늘 계획과 같지는
# 않습니다. 로봇이 출발한 뒤에 문이 닫힙니다. 로봇은 걸음을 내딛기 전에 매번
# 확인해서 실패를 알아채고, 지금 있는 곳에서 다시 계획합니다.

# %%
import heapq

# 글자로 그린 평면도: # 벽, . 빈 바닥, D 문, R 로봇의 출발점, G 목표.
FLOOR = [
    "#############",
    "#R....#.....#",
    "#.###.#.###.#",
    "#.#...D...#.#",
    "#.#.#####.#.#",
    "#.........#G#",
    "#############",
]

# 그림을 좌표(행, 열)로 바꿉니다. WALLS는 모든 벽 칸의 집합이고, 문·출발점·목표는
# next(...)가 그림에서 그 글자가 처음 나오는 칸을 돌려줍니다.
WALLS = {(r, c) for r, row in enumerate(FLOOR) for c, ch in enumerate(row) if ch == "#"}
DOOR = next((r, c) for r, row in enumerate(FLOOR) for c, ch in enumerate(row) if ch == "D")
START = next((r, c) for r, row in enumerate(FLOOR) for c, ch in enumerate(row) if ch == "R")
GOAL = next((r, c) for r, row in enumerate(FLOOR) for c, ch in enumerate(row) if ch == "G")


# %%
# A*: (지금까지 온 걸음 + 남았다고 짐작한 걸음)이 가장 작은 칸을 먼저 펼칩니다.
# 짐작은 맨해튼 거리, 곧 떨어진 행 수 더하기 떨어진 열 수입니다.
# "blocked"는 로봇이 들어갈 수 없다고 믿는 칸의 집합입니다.
def astar(start, goal, blocked):
    def guess(p):
        return abs(p[0] - goal[0]) + abs(p[1] - goal[1])

    # heapq는 heappop이 가장 작은 항목을 돌려주도록 리스트를 정돈해 둡니다.
    frontier = [(guess(start), 0, start)]
    parent = {start: None}          # 어느 칸에서 왔는지 (경로를 복원하려고)
    g_best = {start: 0}             # 각 칸에 도달하는 데 지금까지 찾은 최소 걸음 수
    while frontier:
        _, g, cur = heapq.heappop(frontier)
        if cur == goal:
            path = [cur]
            while parent[path[-1]]:
                path.append(parent[path[-1]])
            return path[::-1]       # 부모를 거꾸로 따라왔으니 리스트를 뒤집음
        for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:     # 오른쪽, 아래, 왼쪽, 위
            nxt = (cur[0] + dr, cur[1] + dc)
            # 막힌 칸과, 이미 그만큼 적은 걸음으로 도달한 칸은 건너뜀
            # (1e9는 "아직 도달하지 못함"을 뜻하는 아주 큰 수)
            if nxt in blocked or g + 1 >= g_best.get(nxt, 1e9):
                continue
            g_best[nxt], parent[nxt] = g + 1, cur
            heapq.heappush(frontier, (g + 1 + guess(nxt), g + 1, nxt))
    return None                     # 경로가 없음


# 평면도를 그립니다. 계획은 * 표시, 로봇은 R, 문은 D(열림) 또는 X(닫힘)입니다.
def draw(path, robot, closed):
    grid = [list(row.replace("R", ".")) for row in FLOOR]
    for r, c in path:
        if grid[r][c] == ".":
            grid[r][c] = "*"
    grid[DOOR[0]][DOOR[1]] = "X" if closed else "D"
    grid[robot[0]][robot[1]] = "R"
    return "\n".join("".join(row) for row in grid)


# %%
# 로봇이 가진 세계 모형에서는 문이 열려 있습니다 (벽만 길을 막습니다).
# 현실: 문은 시간 3에 닫히고, 로봇은 그것을 모릅니다.
believed_blocked = set(WALLS)
door_closes_at = 3

robot, t = START, 0
plan = astar(robot, GOAL, believed_blocked)
print(f"t={t}: initial plan, {len(plan) - 1} steps\n{draw(plan, robot, False)}\n")

# %%
# 계획-행동-감시-재계획 루프. 걸음마다 먼저 다음 칸을 실제로 막힌 곳과 비교합니다.
# 막혀 있으면 모형을 고치고 다시 계획하고, 아니면 걸음을 내딛습니다.
while robot != GOAL:
    actually_blocked = WALLS | ({DOOR} if t >= door_closes_at else set())
    nxt = plan[plan.index(robot) + 1]
    if nxt in actually_blocked:                         # 행동 전에 감시
        print(f"t={t}: next step {nxt} is blocked -- the door is closed. Replanning.")
        believed_blocked.add(nxt)                       # 모형을 갱신
        plan = astar(robot, GOAL, believed_blocked)
        if plan is None:
            print("no route left")
            break
        print(f"t={t}: new plan, {len(plan) - 1} more steps\n{draw(plan, robot, True)}\n")
        continue
    robot = nxt
    t += 1

print(f"t={t}: robot at {robot}, goal reached: {robot == GOAL}")

# %%
# 로봇은 바로 다음 걸음만 확인합니다. 새로운 것을 감지할 때마다 남은 계획 전체를
# 다시 확인했다면 닫힌 문을 더 일찍 알아챘을 것입니다. 해 보기: 문을 t = 0에
# 닫거나, t = 8(로봇이 이미 문을 지난 뒤)에 닫아 보세요. 무엇이 달라지나요?
# 두 번째 길이 없다면 어떻게 해야 할까요?
