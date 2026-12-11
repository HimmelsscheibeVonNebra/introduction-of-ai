# A heuristic tells the search where to look
# One search loop, four different rules for choosing the next cell:
#   UCS          f = g          (cost so far; no heuristic)
#   greedy       f = h          (estimated cost still to go)
#   A*           f = g + h      (both together)
#   weighted A*  f = g + 3h     (h counted three times, so it can overestimate)
# h is the Manhattan distance to the goal. Every step costs 1.

# %%
import heapq

# The map. S = start, G = goal, # = wall, . = free cell.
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

# Look at every cell and remember where S and G are, as (row, column).
START = next((r, c) for r in range(ROWS) for c in range(COLS) if GRID[r][c] == "S")
GOAL = next((r, c) for r in range(ROWS) for c in range(COLS) if GRID[r][c] == "G")
print("grid:", ROWS, "rows x", COLS, "columns")
print("start:", START, "  goal:", GOAL)


# The cells we can step to from `cell`: up, down, left or right, if that cell
# is inside the grid and is not a wall.
def neighbours(cell):
    r, c = cell
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < ROWS and 0 <= nc < COLS and GRID[nr][nc] != "#":
            yield (nr, nc)


# The heuristic: rows apart plus columns apart. It ignores the walls, so it
# can only be too small, never too big.
def manhattan(cell):
    return abs(cell[0] - GOAL[0]) + abs(cell[1] - GOAL[1])


# %%
# By hand first: the estimate for the start, and g, h and g + h for each of
# its neighbours (one step away, so g = 1).
print("h(start) =", manhattan(START))
for n in neighbours(START):
    g = 1
    h = manhattan(n)
    print(f"  neighbour {n}: g = {g}, h = {h:2}, g + h = {g + h:2}")


# %%
# One search loop for all four strategies. The frontier is a priority queue:
# heapq always hands back the entry with the smallest priority first.
# `priority(g, cell)` is the rule that makes the strategies different.
def best_first(priority):
    frontier = [(priority(0, START), 0, START)]
    parent = {START: None}          # how we reached each cell, to rebuild the path
    best_g = {START: 0}             # cheapest known cost to each cell
    expanded = set()                # cells already taken out and examined
    while frontier:
        _, g, cell = heapq.heappop(frontier)
        if cell in expanded:
            continue
        expanded.add(cell)
        if cell == GOAL:
            # Walk back from the goal through the parents to get the path.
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


# The four rules, each written as a tiny function of g and the cell.
STRATEGIES = {
    "UCS":         lambda g, n: g,
    "greedy":      lambda g, n: manhattan(n),
    "A*":          lambda g, n: g + manhattan(n),
    "weighted A*": lambda g, n: g + 3 * manhattan(n),
}

# %%
# Run all four. Path cost = number of steps; expanded = cells examined.
results = {}
for name, priority in STRATEGIES.items():
    path, expanded = best_first(priority)
    results[name] = (path, expanded)
    print(f"{name:12} path cost {len(path) - 1:3}   expanded {len(expanded):4} of {ROWS * COLS} cells")


# %%
# Draw a map for a strategy: * = the path found, + = examined but not on it.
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
# What the maps show:
# UCS spreads out in every direction like a ripple and examines most of the grid.
# Greedy rushes "downhill" in h along the wall, which takes it the long way
# round: few cells examined, but a longer path.
# A* finds the shortest path while examining far fewer cells than UCS, because
# its estimate never overestimates (it is ADMISSIBLE).
# Weighted A* (3h can overestimate) is fast but loses that guarantee: here it
# returns the same longer path as greedy.

# %%
# Try: extend the wall up to the top row, so the only way round is at the
# bottom. Predict each strategy's path cost before you run it.
