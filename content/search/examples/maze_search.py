# Breadth-first, depth-first and uniform-cost search in a maze
# The same problem, three strategies. S is the start, G the goal, # a wall,
# and ~ is mud that costs 5 to step into (every other step costs 1).
# Compare path length, path cost and how many nodes each search expanded.

# %%
from collections import deque
import heapq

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
START = next((r, c) for r in range(ROWS) for c in range(COLS) if MAZE[r][c] == "S")
GOAL = next((r, c) for r in range(ROWS) for c in range(COLS) if MAZE[r][c] == "G")


def actions(state):
    """Successor function: the four neighbouring cells that are not walls."""
    r, c = state
    for dr, dc in [(0, 1), (0, -1), (-1, 0), (1, 0)]:       # right, left, up, down
        nr, nc = r + dr, c + dc
        if MAZE[nr][nc] != "#":
            yield (nr, nc)


def step_cost(state):
    r, c = state
    return 5 if MAZE[r][c] == "~" else 1


def path_from(parents, node):
    path = [node]
    while parents[node] is not None:
        node = parents[node]
        path.append(node)
    return path[::-1]


# %%
def bfs():
    frontier = deque([START])                  # FIFO queue
    parents = {START: None}                    # also the "reached" set
    expanded = 0
    while frontier:
        node = frontier.popleft()
        expanded += 1
        if node == GOAL:
            return path_from(parents, node), expanded
        for child in actions(node):
            if child not in parents:
                parents[child] = node
                frontier.append(child)


def dfs():
    frontier = [START]                         # LIFO stack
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


def ucs():
    frontier = [(0, START)]                    # priority queue ordered by path cost g
    parents = {START: None}
    best_g = {START: 0}
    expanded = 0
    while frontier:
        g, node = heapq.heappop(frontier)
        if g > best_g[node]:
            continue                           # an outdated queue entry
        expanded += 1
        if node == GOAL:                       # goal test when EXPANDED, not when generated
            return path_from(parents, node), expanded
        for child in actions(node):
            new_g = g + step_cost(child)
            if new_g < best_g.get(child, float("inf")):
                best_g[child] = new_g
                parents[child] = node
                heapq.heappush(frontier, (new_g, child))


# %%
def show(path):
    grid = [list(row) for row in MAZE]
    for r, c in path[1:-1]:
        grid[r][c] = "*" if grid[r][c] == "." else "o"     # o = path through mud
    return "\n".join("".join(row) for row in grid)


for name, search in [("BFS", bfs), ("DFS", dfs), ("UCS", ucs)]:
    path, expanded = search()
    cost = sum(step_cost(s) for s in path[1:])
    print(f"{name}: {len(path) - 1} steps, cost {cost}, expanded {expanded} nodes")
    print(show(path))
    print()

# %%
# BFS finds the path with the FEWEST STEPS -- straight through the mud.
# UCS finds the CHEAPEST path, which is longer but avoids the mud.
# DFS finds *a* path -- here a long detour -- and which one depends only on
# the order in which actions() lists the moves.
# Try: reorder the four moves in actions(). Which results change, and which
# never can? (Hint: BFS and UCS are guaranteed something; DFS is not.)
