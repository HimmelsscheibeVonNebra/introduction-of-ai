# Execution monitoring and replanning
# A delivery robot plans a route with A*, then executes it one step at a time.
# The world does not always match the plan: a door closes after the robot has
# set off. The robot checks each step before taking it, notices the failure,
# and plans again from where it is.

# %%
import heapq

FLOOR = """
#############
#R....#.....#
#.###.#.###.#
#.#...D...#.#
#.#.#####.#.#
#.........#G#
#############
""".strip().splitlines()

WALLS = {(r, c) for r, row in enumerate(FLOOR) for c, ch in enumerate(row) if ch == "#"}
DOOR = next((r, c) for r, row in enumerate(FLOOR) for c, ch in enumerate(row) if ch == "D")
START = next((r, c) for r, row in enumerate(FLOOR) for c, ch in enumerate(row) if ch == "R")
GOAL = next((r, c) for r, row in enumerate(FLOOR) for c, ch in enumerate(row) if ch == "G")


def astar(start, goal, blocked):
    h = lambda p: abs(p[0] - goal[0]) + abs(p[1] - goal[1])
    frontier = [(h(start), 0, start)]
    parent, g_best = {start: None}, {start: 0}
    while frontier:
        _, g, cur = heapq.heappop(frontier)
        if cur == goal:
            path = [cur]
            while parent[path[-1]]:
                path.append(parent[path[-1]])
            return path[::-1]
        for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            nxt = (cur[0] + dr, cur[1] + dc)
            if nxt in blocked or g + 1 >= g_best.get(nxt, 1e9):
                continue
            g_best[nxt], parent[nxt] = g + 1, cur
            heapq.heappush(frontier, (g + 1 + h(nxt), g + 1, nxt))
    return None


def draw(path, robot, closed):
    grid = [list(row.replace("R", ".").replace("G", "G")) for row in FLOOR]
    for r, c in path:
        if grid[r][c] == ".":
            grid[r][c] = "*"
    grid[DOOR[0]][DOOR[1]] = "X" if closed else "D"
    grid[robot[0]][robot[1]] = "R"
    return "\n".join("".join(row) for row in grid)


# %%
# The robot's model: the door is open. Reality: the door closes at time step 3.
believed_blocked = set(WALLS)
door_closes_at = 3

robot, t = START, 0
plan = astar(robot, GOAL, believed_blocked)
print(f"t={t}: initial plan, {len(plan) - 1} steps\n{draw(plan, robot, False)}\n")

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
