# 휴리스틱은 탐색이 볼 곳을 알려 준다
# 탐색 루프 하나에, 다음 칸을 고르는 규칙 네 가지:
#   UCS          f = g          (지금까지 든 비용; 휴리스틱 없음)
#   greedy       f = h          (앞으로 남은 비용의 어림값)
#   A*           f = g + h      (둘을 함께)
#   weighted A*  f = g + 3h     (h를 세 번 세므로 실제보다 크게 어림할 수 있음)
# h는 목표까지의 맨해튼 거리입니다. 한 걸음의 비용은 1입니다.

# %%
import heapq

# 지도. S = 출발, G = 목표, # = 벽, . = 빈칸.
GRID = """
........................
.............S#.........
..............#.........
..............#.........
..............#.........
..............#.........
..............#.........
..............#.........
..............#.........
..............#.G.......
..............#.........
........................
........................
""".strip().splitlines()

ROWS, COLS = len(GRID), len(GRID[0])

# 모든 칸을 살펴 S와 G가 있는 곳을 (행, 열)로 기억합니다.
START = next((r, c) for r in range(ROWS) for c in range(COLS) if GRID[r][c] == "S")
GOAL = next((r, c) for r in range(ROWS) for c in range(COLS) if GRID[r][c] == "G")
print("grid:", ROWS, "rows x", COLS, "columns")
print("start:", START, "  goal:", GOAL)


# `cell`에서 한 걸음에 갈 수 있는 칸: 위, 아래, 왼쪽, 오른쪽 가운데
# 격자 안에 있고 벽이 아닌 칸.
def neighbours(cell):
    r, c = cell
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < ROWS and 0 <= nc < COLS and GRID[nr][nc] != "#":
            yield (nr, nc)


# 휴리스틱: 행의 차이 더하기 열의 차이. 벽을 무시하므로
# 실제보다 작을 수는 있어도 클 수는 없습니다.
def manhattan(cell):
    return abs(cell[0] - GOAL[0]) + abs(cell[1] - GOAL[1])


# %%
# 먼저 손으로: 출발점의 어림값, 그리고 이웃 칸마다 g, h, g + h
# (한 걸음 떨어져 있으므로 g = 1).
print("h(start) =", manhattan(START))
for n in neighbours(START):
    g = 1
    h = manhattan(n)
    print(f"  neighbour {n}: g = {g}, h = {h:2}, g + h = {g + h:2}")


# %%
# 네 전략이 함께 쓰는 탐색 루프 하나. 프런티어는 우선순위 큐입니다.
# heapq는 언제나 우선순위 값이 가장 작은 항목을 먼저 꺼내 줍니다.
# 전략마다 다른 것은 `priority(g, cell)` 규칙뿐입니다.
def best_first(priority):
    frontier = [(priority(0, START), 0, START)]
    parent = {START: None}          # 각 칸에 어디서 왔는지 (경로를 되짚기 위해)
    best_g = {START: 0}             # 각 칸까지 지금까지 알려진 가장 싼 비용
    expanded = set()                # 이미 꺼내서 살펴본 칸
    while frontier:
        _, g, cell = heapq.heappop(frontier)
        if cell in expanded:
            continue
        expanded.add(cell)
        if cell == GOAL:
            # 목표에서 출발해 부모를 거꾸로 따라가며 경로를 만듭니다.
            path = [cell]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])
            return path[::-1], expanded
        for nxt in neighbours(cell):
            new_g = g + 1
            if new_g < best_g.get(nxt, float("inf")):
                best_g[nxt] = new_g
                parent[nxt] = cell
                heapq.heappush(frontier, (priority(new_g, nxt), new_g, nxt))


# 네 가지 규칙. 각각 g와 칸을 받는 작은 함수로 씁니다.
STRATEGIES = {
    "UCS":         lambda g, n: g,
    "greedy":      lambda g, n: manhattan(n),
    "A*":          lambda g, n: g + manhattan(n),
    "weighted A*": lambda g, n: g + 3 * manhattan(n),
}

# %%
# 넷을 모두 실행합니다. 경로 비용 = 걸음 수, 확장 = 살펴본 칸 수.
results = {}
for name, priority in STRATEGIES.items():
    path, expanded = best_first(priority)
    results[name] = (path, expanded)
    print(f"{name:12} path cost {len(path) - 1:3}   expanded {len(expanded):4} of {ROWS * COLS} cells")


# %%
# 전략 하나의 지도를 그립니다: * = 찾은 경로, + = 살펴봤지만 경로가 아닌 칸.
def show(name):
    path, expanded = results[name]
    on_path = set(path)
    rows = []
    for r in range(ROWS):
        row = ""
        for c in range(COLS):
            ch = GRID[r][c]
            if ch in "SG#":
                row += ch
            elif (r, c) in on_path:
                row += "*"
            elif (r, c) in expanded:
                row += "+"
            else:
                row += "."
        rows.append(row)
    return "\n".join(rows)


for name in ["UCS", "greedy", "A*"]:
    print(f"\n{name}  (* = path, + = expanded but not on the path)")
    print(show(name))

# %%
# 지도에서 보이는 것:
# UCS는 물결처럼 모든 방향으로 퍼지며 격자 대부분을 살펴봅니다.
# 탐욕적 탐색은 h가 줄어드는 쪽으로 벽을 따라 달려가다가 먼 길로 돌아갑니다:
# 살펴본 칸은 적지만 경로가 더 깁니다.
# A*는 UCS보다 훨씬 적은 칸만 살펴보고도 최단 경로를 찾습니다. 어림값이
# 결코 실제보다 크지 않기 때문입니다(허용적, ADMISSIBLE).
# 가중 A*(3h는 실제보다 클 수 있음)는 빠르지만 그 보장을 잃습니다: 여기서는
# 탐욕적 탐색과 같은 더 긴 경로를 돌려줍니다.

# %%
# 해 보기: 벽을 맨 윗줄까지 늘려서 아래쪽으로만 돌아갈 수 있게 하세요.
# 실행하기 전에 각 전략의 경로 비용을 먼저 예측해 보세요.
