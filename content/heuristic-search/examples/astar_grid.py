# A heuristic tells the search where to look
# One search loop, four priority functions:
#   UCS          f = g            (cost so far; no heuristic)
#   greedy       f = h            (estimated cost to go)
#   A*           f = g + h
#   weighted A*  f = g + 3h       (an inadmissible heuristic: it can overestimate)
# h is the Manhattan distance to the goal. Every step costs 1.

# %%
import heapq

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
START = next((r, c) for r in range(ROWS) for c in range(COLS) if GRID[r][c] == "S")
GOAL = next((r, c) for r in range(ROWS) for c in range(COLS) if GRID[r][c] == "G")


def neighbours(cell):
    r, c = cell
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < ROWS and 0 <= nc < COLS and GRID[nr][nc] != "#":
            yield (nr, nc)


def manhattan(cell):
    return abs(cell[0] - GOAL[0]) + abs(cell[1] - GOAL[1])


def best_first(priority):
    """Generic best-first search: always expand the node with the smallest priority."""
    frontier = [(priority(0, START), 0, START)]
    parent = {START: None}
    best_g = {START: 0}
    expanded = set()
    while frontier:
        _, g, cell = heapq.heappop(frontier)
        if cell in expanded:
            continue
        expanded.add(cell)
        if cell == GOAL:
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


STRATEGIES = {
    "UCS":         lambda g, n: g,
    "greedy":      lambda g, n: manhattan(n),
    "A*":          lambda g, n: g + manhattan(n),
    "weighted A*": lambda g, n: g + 3 * manhattan(n),
}

# %%
results = {}
for name, priority in STRATEGIES.items():
    path, expanded = best_first(priority)
    results[name] = (path, expanded)
    print(f"{name:12} path cost {len(path) - 1:3}   expanded {len(expanded):4} of {ROWS * COLS} cells")

# %%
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
# UCS spreads out in every direction like a ripple and expands most of the grid.
# Greedy heads straight "downhill" in h along the wall, which takes it the
# long way round: few expansions, but a longer path.
# A* finds the optimal path while expanding a fraction of what UCS needs,
# because its heuristic never overestimates (it is ADMISSIBLE).
# Weighted A* (3h may overestimate) is fast but gives up that guarantee --
# here it returns the same longer path as greedy.
# Try: extend the wall up to the top row, so the only way round is at the
# bottom. Predict each strategy's path cost before you run it.
