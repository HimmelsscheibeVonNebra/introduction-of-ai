# BFS, DFS and UCS in a maze
# The same maze, three strategies. S is the start, G the goal, # a wall, and
# ~ is mud that costs 5 to step into (every other step costs 1).
# Compare the number of steps, the total cost, and how many cells each search examined.

# %%
from collections import deque
import heapq

# The maze, one string per row.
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

# Find S and G by looking at every cell. A position is a pair (row, column).
START = next((r, c) for r in range(ROWS) for c in range(COLS) if MAZE[r][c] == "S")
GOAL = next((r, c) for r in range(ROWS) for c in range(COLS) if MAZE[r][c] == "G")
print("start:", START, "  goal:", GOAL)


# The cells we can walk to from a cell: right, left, up, down, unless it is a wall.
# The maze has a wall all round it, so we never step outside the grid.
def actions(state):
    r, c = state
    for dr, dc in [(0, 1), (0, -1), (-1, 0), (1, 0)]:
        nr, nc = r + dr, c + dc
        if MAZE[nr][nc] != "#":
            yield (nr, nc)


# What it costs to step INTO a cell: 5 for mud, 1 for everything else.
def step_cost(state):
    r, c = state
    return 5 if MAZE[r][c] == "~" else 1


# Rebuild the path by following the "who did we come from" links back to the start.
def path_from(parents, node):
    path = [node]
    while parents[node] is not None:
        node = parents[node]
        path.append(node)
    return path[::-1]


# %%
# Breadth-first search: the frontier is a queue (first in, first out), so the
# cells closest to the start, counted in steps, are examined first.
def bfs():
    frontier = deque([START])
    parents = {START: None}          # also tells us which cells we have already seen
    expanded = 0                     # how many cells we have taken out and examined
    while frontier:
        node = frontier.popleft()
        expanded += 1
        if node == GOAL:
            return path_from(parents, node), expanded
        for child in actions(node):
            if child not in parents:
                parents[child] = node
                frontier.append(child)


# Depth-first search: the frontier is a stack (last in, first out), so we keep
# going down the newest road until we hit a dead end.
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


# Uniform-cost search: the frontier is a priority queue, which always hands back
# the entry with the smallest cost so far (g) first.
def ucs():
    frontier = [(0, START)]          # entries are (cost so far, cell)
    parents = {START: None}
    best_g = {START: 0}              # cheapest cost found so far for each cell
    expanded = 0
    while frontier:
        g, node = heapq.heappop(frontier)
        if g > best_g[node]:
            continue                 # an old entry; a cheaper way was found later
        expanded += 1
        if node == GOAL:             # test for the goal when it is TAKEN OUT, not when it is added
            return path_from(parents, node), expanded
        for child in actions(node):
            new_g = g + step_cost(child)
            if new_g < best_g.get(child, float("inf")):
                best_g[child] = new_g
                parents[child] = node
                heapq.heappush(frontier, (new_g, child))


# %%
# Draw the maze with the path marked: * on a normal cell, o on a mud cell.
def show(path):
    grid = [list(row) for row in MAZE]
    for r, c in path[1:-1]:
        grid[r][c] = "*" if grid[r][c] == "." else "o"
    return "\n".join("".join(row) for row in grid)


# Run the three searches. The cost of a path is the sum of its step costs
# (we do not count the start cell, because we do not step into it).
for name, search in [("BFS", bfs), ("DFS", dfs), ("UCS", ucs)]:
    path, expanded = search()
    cost = sum(step_cost(cell) for cell in path[1:])
    print(f"{name}: {len(path) - 1} steps, cost {cost}, expanded {expanded} nodes")
    print(show(path))
    print()

# %%
# By hand, the BFS path: 10 steps, 3 of them into mud (3 x 5 = 15) and 7 normal
# (7 x 1 = 7), so the cost is 15 + 7 = 22. The UCS path has 14 steps and no mud:
# 14 x 1 = 14. More steps, but cheaper.
bfs_path, _ = bfs()
mud_steps = sum(1 for cell in bfs_path[1:] if step_cost(cell) == 5)
print("BFS path: mud steps =", mud_steps, " normal steps =", len(bfs_path) - 1 - mud_steps)

# %%
# BFS finds the path with the FEWEST STEPS, straight through the mud.
# UCS finds the CHEAPEST path, which is longer but avoids the mud.
# DFS finds *a* path, here a long detour, and which one depends only on the
# order in which actions() lists the moves.

# %%
# Try: reorder the four moves in actions(). Which results change, and which
# never can? (Hint: BFS and UCS are guaranteed something; DFS is not.)
