# 미로에서 BFS, DFS, UCS
# 같은 미로를 세 가지 전략으로 풉니다. S는 출발점, G는 목표, #는 벽, ~는 진흙입니다.
# 진흙 칸에 들어가는 데는 비용 5가 들고, 나머지 걸음은 비용이 1입니다.
# 걸음 수, 전체 비용, 그리고 각 탐색이 살펴본 칸의 수를 비교해 보세요.

# %%
from collections import deque
import heapq

# 미로: 한 줄이 한 행입니다.
MAZE = """
#############
#...........#
#.#####.###.#
#S~~~......G#
#.#####.#.#.#
#.......#...#
#############
""".strip().splitlines()

ROWS, COLS = len(MAZE), len(MAZE[0])

# 모든 칸을 훑어서 S와 G를 찾습니다. 위치는 (행, 열) 쌍입니다.
START = next((r, c) for r in range(ROWS) for c in range(COLS) if MAZE[r][c] == "S")
GOAL = next((r, c) for r in range(ROWS) for c in range(COLS) if MAZE[r][c] == "G")
print("start:", START, "  goal:", GOAL)


# 어떤 칸에서 걸어갈 수 있는 칸들: 오른쪽, 왼쪽, 위, 아래. 벽이면 제외합니다.
# 미로 둘레가 모두 벽이라서 격자 밖으로 나갈 일은 없습니다.
def actions(state):
    r, c = state
    for dr, dc in [(0, 1), (0, -1), (-1, 0), (1, 0)]:
        nr, nc = r + dr, c + dc
        if MAZE[nr][nc] != "#":
            yield (nr, nc)


# 어떤 칸으로 들어갈 때 드는 비용: 진흙이면 5, 나머지는 1.
def step_cost(state):
    r, c = state
    return 5 if MAZE[r][c] == "~" else 1


# "어디서 왔는지" 기록을 따라 출발점까지 거슬러 올라가며 경로를 다시 만듭니다.
def path_from(parents, node):
    path = [node]
    while parents[node] is not None:
        node = parents[node]
        path.append(node)
    return path[::-1]


# %%
# 너비 우선 탐색: 프런티어가 큐(먼저 들어온 것이 먼저 나감)라서
# 걸음 수로 출발점에 가까운 칸부터 살펴봅니다.
def bfs():
    frontier = deque([START])
    parents = {START: None}          # 이미 본 칸이 어디인지도 알려 줍니다
    expanded = 0                     # 꺼내서 살펴본 칸의 수
    while frontier:
        node = frontier.popleft()
        expanded += 1
        if node == GOAL:
            return path_from(parents, node), expanded
        for child in actions(node):
            if child not in parents:
                parents[child] = node
                frontier.append(child)


# 깊이 우선 탐색: 프런티어가 스택(나중에 들어온 것이 먼저 나감)이라서
# 막다른 길에 닿을 때까지 가장 최근의 길로 계속 내려갑니다.
def dfs():
    frontier = [START]
    parents = {START: None}
    expanded = 0
    while frontier:
        node = frontier.pop()
        expanded += 1
        if node == GOAL:
            return path_from(parents, node), expanded
        for child in actions(node):
            if child not in parents:
                parents[child] = node
                frontier.append(child)


# 균일 비용 탐색: 프런티어가 우선순위 큐라서, 지금까지의 비용(g)이
# 가장 작은 항목을 항상 먼저 꺼내 줍니다.
def ucs():
    frontier = [(0, START)]          # 항목은 (지금까지의 비용, 칸)
    parents = {START: None}
    best_g = {START: 0}              # 칸마다 지금까지 찾은 가장 싼 비용
    expanded = 0
    while frontier:
        g, node = heapq.heappop(frontier)
        if g > best_g[node]:
            continue                 # 낡은 항목: 나중에 더 싼 길이 발견되었습니다
        expanded += 1
        if node == GOAL:             # 목표 검사는 줄에 넣을 때가 아니라 "꺼낼 때" 합니다
            return path_from(parents, node), expanded
        for child in actions(node):
            new_g = g + step_cost(child)
            if new_g < best_g.get(child, float("inf")):
                best_g[child] = new_g
                parents[child] = node
                heapq.heappush(frontier, (new_g, child))


# %%
# 경로를 표시한 미로를 그립니다: 보통 칸은 *, 진흙 칸은 o.
def show(path):
    grid = [list(row) for row in MAZE]
    for r, c in path[1:-1]:
        grid[r][c] = "*" if grid[r][c] == "." else "o"
    return "\n".join("".join(row) for row in grid)


# 세 탐색을 실행합니다. 경로의 비용은 걸음마다의 비용을 더한 값입니다
# (출발점에는 "들어가지" 않으므로 세지 않습니다).
for name, search in [("BFS", bfs), ("DFS", dfs), ("UCS", ucs)]:
    path, expanded = search()
    cost = sum(step_cost(cell) for cell in path[1:])
    print(f"{name}: {len(path) - 1} steps, cost {cost}, expanded {expanded} nodes")
    print(show(path))
    print()

# %%
# 손으로 따져 보면 BFS 경로는 10걸음이고, 그중 3걸음이 진흙(3 x 5 = 15), 7걸음이
# 보통 칸(7 x 1 = 7)이라 비용은 15 + 7 = 22입니다. UCS 경로는 14걸음이고 진흙이
# 없어서 14 x 1 = 14입니다. 걸음은 더 많지만 더 쌉니다.
bfs_path, _ = bfs()
mud_steps = sum(1 for cell in bfs_path[1:] if step_cost(cell) == 5)
print("BFS path: mud steps =", mud_steps, " normal steps =", len(bfs_path) - 1 - mud_steps)

# %%
# BFS는 진흙을 곧장 가로지르는, 걸음 수가 "가장 적은" 길을 찾습니다.
# UCS는 더 길지만 진흙을 피하는, 비용이 "가장 싼" 길을 찾습니다.
# DFS는 "어떤" 길(여기서는 긴 우회로)을 찾을 뿐이고, 어느 길일지는
# actions()가 이동을 나열하는 순서에만 달려 있습니다.

# %%
# 해 보기: actions() 안의 네 가지 이동 순서를 바꿔 보세요. 어느 결과가 바뀌고
# 어느 결과는 절대 바뀔 수 없나요? (힌트: BFS와 UCS는 보장되는 것이 있고, DFS는 없습니다.)
