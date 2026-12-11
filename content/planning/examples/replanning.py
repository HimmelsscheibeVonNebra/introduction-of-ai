# Execution monitoring and replanning
# A delivery robot plans a route with A*, then executes it one step at a time.
# The world does not always match the plan: a door closes after the robot has
# set off. The robot checks each step before taking it, notices the failure,
# and plans again from where it is.

# %%
import heapq

# The floor plan as a picture made of text: # wall, . free floor, D door,
# R the robot's start, G the goal.
FLOOR = [
    "#############",
    "#R....#.....#",
    "#.###.#.###.#",
    "#.#...D...#.#",
    "#.#.#####.#.#",
    "#.........#G#",
    "#############",
]

# Turn the picture into coordinates (row, column). WALLS is a set of all wall
# cells; for the door, the start and the goal, next(...) returns the first
# cell where the picture shows that letter.
WALLS = {(r, c) for r, row in enumerate(FLOOR) for c, ch in enumerate(row) if ch == "#"}
DOOR = next((r, c) for r, row in enumerate(FLOOR) for c, ch in enumerate(row) if ch == "D")
START = next((r, c) for r, row in enumerate(FLOOR) for c, ch in enumerate(row) if ch == "R")
GOAL = next((r, c) for r, row in enumerate(FLOOR) for c, ch in enumerate(row) if ch == "G")


# %%
# A*: always expand the cell with the smallest (steps so far + guessed steps
# left). The guess is the Manhattan distance: rows apart plus columns apart.
# "blocked" is the set of cells the robot believes it cannot enter.
def astar(start, goal, blocked):
    def guess(p):
        return abs(p[0] - goal[0]) + abs(p[1] - goal[1])

    # heapq keeps the list ordered so that heappop returns the smallest item.
    frontier = [(guess(start), 0, start)]
    parent = {start: None}          # which cell we came from (to rebuild the path)
    g_best = {start: 0}             # fewest steps found so far to reach each cell
    while frontier:
        _, g, cur = heapq.heappop(frontier)
        if cur == goal:
            path = [cur]
            while parent[path[-1]]:
                path.append(parent[path[-1]])
            return path[::-1]       # we followed parents backwards: reverse the list
        for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:     # right, down, left, up
            nxt = (cur[0] + dr, cur[1] + dc)
            # skip blocked cells, and cells we already reached in as few steps
            # (1e9 is a huge number meaning "not reached yet")
            if nxt in blocked or g + 1 >= g_best.get(nxt, 1e9):
                continue
            g_best[nxt], parent[nxt] = g + 1, cur
            heapq.heappush(frontier, (g + 1 + guess(nxt), g + 1, nxt))
    return None                     # no route exists


# Draw the floor with the plan as * marks, the robot as R, and the door as
# D (open) or X (closed).
def draw(path, robot, closed):
    grid = [list(row.replace("R", ".")) for row in FLOOR]
    for r, c in path:
        if grid[r][c] == ".":
            grid[r][c] = "*"
    grid[DOOR[0]][DOOR[1]] = "X" if closed else "D"
    grid[robot[0]][robot[1]] = "R"
    return "\n".join("".join(row) for row in grid)


# %%
# The robot's model of the world says the door is open (only walls block).
# Reality: the door closes at time step 3, and the robot does not know.
believed_blocked = set(WALLS)
door_closes_at = 3

robot, t = START, 0
plan = astar(robot, GOAL, believed_blocked)
print(f"t={t}: initial plan, {len(plan) - 1} steps\n{draw(plan, robot, False)}\n")

# %%
# The plan-act-monitor-replan loop. Before every step, compare the next cell
# with what is really blocked. If it is blocked, fix the model and plan again;
# otherwise take the step.
while robot != GOAL:
    actually_blocked = WALLS | ({DOOR} if t >= door_closes_at else set())
    nxt = plan[plan.index(robot) + 1]
    if nxt in actually_blocked:                         # monitor before acting
        print(f"t={t}: next step {nxt} is blocked -- the door is closed. Replanning.")
        believed_blocked.add(nxt)                       # update the model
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
# The robot only checks the NEXT step. It could have noticed the closed door
# sooner if it re-checked the whole remaining plan whenever it perceived
# something new. Try: close the door at t = 0, or at t = 8 (when the robot is
# already past it). What changes? And what should happen if there is no
# second route?
