# Map, plan, follow: occupancy grid + A* + pure pursuit
# The three steps of a mobile robot's navigation stack. (1) Mapping: from
# simulated LiDAR scans the robot builds an occupancy grid, each cell storing
# the log-odds that it is occupied. (2) Planning: A* finds a shortest path on
# that grid, after "inflating" obstacles by the robot's radius. (3) Control:
# a pure-pursuit controller steers a wheeled robot along the path. Poses are
# assumed known here; doing mapping and localisation together is SLAM.

# %%
import heapq
import numpy as np
import matplotlib
matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
RES, SIZE = 0.2, 50                    # 0.2 m cells, 50 x 50 cells = 10 m x 10 m room

# The true world (the robot never sees this directly).
world = np.zeros((SIZE, SIZE), bool)
world[0, :] = world[-1, :] = world[:, 0] = world[:, -1] = True   # outer walls
world[0:32, 16:18] = True              # a wall from the bottom, gap at the top
world[18:50, 33:35] = True             # a wall from the top, gap at the bottom
world[8:14, 24:29] = True              # a box
world[36:42, 6:11] = True              # another box


def cell(p):
    return int(p[1] / RES), int(p[0] / RES)        # (row, col) from (x, y) in metres


# %%
# 1. Mapping with a simulated LiDAR
N_BEAMS, MAX_RANGE = 120, 6.0
L_OCC, L_FREE = 0.85, -0.6             # log-odds added for a hit / for a cell passed through
logodds = np.zeros((SIZE, SIZE))


def lidar(pose):
    """Cast beams through the true world; return the measured range of each beam."""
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


def integrate(pose, scan):
    for a, r in zip(np.linspace(-np.pi, np.pi, N_BEAMS, endpoint=False), scan):
        for d in np.arange(0, r - RES / 2, RES / 2):          # free space along the beam
            rr, cc = cell((pose[0] + d * np.cos(a), pose[1] + d * np.sin(a)))
            logodds[rr, cc] += L_FREE / 2
        if r < MAX_RANGE:                                     # the beam hit something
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
# 2. Planning with A*
ROBOT_RADIUS = 0.3
blocked = occupied | unknown                       # be cautious: unknown is not free
k = int(np.ceil(ROBOT_RADIUS / RES))
inflated = blocked.copy()
for dr in range(-k, k + 1):
    for dc in range(-k, k + 1):
        if dr * dr + dc * dc <= k * k:
            inflated |= np.roll(np.roll(blocked, dr, 0), dc, 1)


def astar(start, goal, grid):
    moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, 2 ** 0.5), (1, -1, 2 ** 0.5), (-1, 1, 2 ** 0.5), (-1, -1, 2 ** 0.5)]
    h = lambda c: np.hypot(c[0] - goal[0], c[1] - goal[1])  # straight-line distance: never overestimates
    frontier, came, g = [(h(start), start)], {start: None}, {start: 0.0}
    expanded = 0
    while frontier:
        _, cur = heapq.heappop(frontier)
        expanded += 1
        if cur == goal:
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
            if ng < g.get(nxt, np.inf):
                g[nxt], came[nxt] = ng, cur
                heapq.heappush(frontier, (ng + h(nxt), nxt))
    return None, np.inf, expanded


START, GOAL = (1.0, 1.0), (9.0, 1.0)
path, length, expanded = astar(cell(START), cell(GOAL), inflated)
print(f"A*: path of {len(path)} cells, length {length * RES:.2f} m, {expanded} cells expanded "
      f"(straight-line distance {np.hypot(GOAL[0]-START[0], GOAL[1]-START[1]):.1f} m)")
waypoints = np.array([((c + 0.5) * RES, (r + 0.5) * RES) for r, c in path])

# %%
# 3. Following the path with pure pursuit
LOOKAHEAD, SPEED, DT = 0.5, 0.5, 0.05
pose = np.array([START[0], START[1], 0.0])
trace, i = [pose.copy()], 0
for t in range(4000):
    if np.hypot(*(pose[:2] - waypoints[-1])) < 0.1:
        break
    while i < len(waypoints) - 1 and np.hypot(*(waypoints[i] - pose[:2])) < LOOKAHEAD:
        i += 1                                            # target: first waypoint a lookahead away
    dx, dy = waypoints[i] - pose[:2]
    alpha = np.arctan2(dy, dx) - pose[2]                  # angle to the target in the robot frame
    curvature = 2 * np.sin(alpha) / max(np.hypot(dx, dy), 1e-6)
    w = np.clip(SPEED * curvature, -2.0, 2.0)
    v = SPEED * (1 + rng.normal(0, 0.05))                 # the motors are not perfect
    pose = pose + DT * np.array([v * np.cos(pose[2]), v * np.sin(pose[2]), w])
    trace.append(pose.copy())
trace = np.array(trace)
dev = np.min(np.linalg.norm(trace[:, None, :2] - waypoints[None], axis=2), axis=1)
hits = sum(world[cell(p)] for p in trace[:, :2])
print(f"pure pursuit: reached the goal in {len(trace) * DT:.1f} s, "
      f"mean distance from the path {dev.mean() * 100:.1f} cm, max {dev.max() * 100:.1f} cm, "
      f"collisions with true walls: {hits}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
ext = [0, SIZE * RES, 0, SIZE * RES]
axes[0].imshow(world, origin="lower", cmap="Greys", extent=ext)
axes[0].scatter(*np.array(scan_poses).T, c="tab:blue", marker="o", label="scan positions")
axes[0].set_title("True world"); axes[0].legend(loc="upper left", fontsize=8)
prob = 1 / (1 + np.exp(-logodds))                         # log-odds back to probability
axes[1].imshow(prob, origin="lower", cmap="Greys", vmin=0, vmax=1, extent=ext)
axes[1].plot(waypoints[:, 0], waypoints[:, 1], "b-", lw=2, label="A* path")
axes[1].plot(trace[:, 0], trace[:, 1], "r--", lw=1.5, label="pure pursuit")
axes[1].plot(*START, "go"); axes[1].plot(*GOAL, "r*", ms=12)
axes[1].set_title("Occupancy grid (grey = unknown) and route"); axes[1].legend(loc="upper left", fontsize=8)
plt.tight_layout()
plt.savefig("map_plan_follow.png", dpi=100)
print("saved map_plan_follow.png")
# notebook-only: plt.show()

# %%
# Each LiDAR beam says two things: the cells it passed through are probably
# free, and the cell where it stopped is probably occupied. Adding log-odds
# lets many noisy beams vote. A* then treats unknown cells as blocked and
# keeps the robot's radius away from walls, so the route squeezes through
# the two gaps instead of the walls. Pure pursuit cuts corners slightly (it
# aims at a point 0.5 m ahead), which is why the inflation margin matters.
# In ROS 2 these three pieces are separate nodes -- e.g. slam_toolbox for the
# map and Nav2's planner and controller servers -- talking over topics.
# Try: set LOOKAHEAD to 0.2 and to 1.5. Which one wobbles, which one cuts
# corners into the walls?
