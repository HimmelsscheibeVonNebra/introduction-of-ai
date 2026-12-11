# Building a map: an occupancy grid
# A robot drives through a room it has never seen, measuring distances with a
# rotating range sensor. It splits the floor into small squares (cells) and
# lets every sensor beam vote: "the cells I passed through are free" and "the
# cell where I stopped is occupied". We build the map twice -- once from the
# robot's true positions, once from positions that drift -- to see why
# mapping and localization have to be solved together (SLAM).

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(3)
RES, SIZE = 0.2, 50          # each cell is 0.2 m wide; 50 x 50 cells = a 10 m x 10 m room

# The true world: True means "something solid is here". The robot never sees
# this array; it only gets distances from its sensor.
world = np.zeros((SIZE, SIZE), dtype=bool)
world[0, :] = world[-1, :] = world[:, 0] = world[:, -1] = True    # outer walls
world[25:27, 0:30] = True                                        # an inner wall from the left
world[8:14, 32:40] = True                                        # a box
world[36:40, 12:16] = True                                       # a pillar


# A cell is (row, column): the row comes from y, the column from x.
def cell(x, y):
    return int(y / RES), int(x / RES)


# %%
# The sensor: 72 beams, one every 5 degrees, each reporting how far it went
# before hitting something (at most 4 m), with a little noise.
ANGLES = np.radians(np.arange(0, 360, 5))
MAX_RANGE = 4.0


def scan(x, y, heading):
    distances = []
    for a in ANGLES:
        r = 0.0
        while r < MAX_RANGE:
            r += RES / 2                                  # walk along the beam in small steps
            row, col = cell(x + r * np.cos(heading + a), y + r * np.sin(heading + a))
            if world[row, col]:
                break
        distances.append(min(r, MAX_RANGE) + rng.normal(0, 0.03))
    return np.array(distances)


# %%
# The robot's route: along the bottom, up the right side, back along the top.
corners = [(1.0, 1.0), (9.0, 1.0), (9.0, 9.0), (1.0, 9.0), (1.0, 6.0)]
true_poses = []
for (x0, y0), (x1, y1) in zip(corners[:-1], corners[1:]):
    heading = np.arctan2(y1 - y0, x1 - x0)
    n = int(round(np.hypot(x1 - x0, y1 - y0) / 0.5))      # one stop every 0.5 m
    for k in range(n):
        true_poses.append((x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n, heading))
print("stops on the route:", len(true_poses))

# Where the robot THINKS it is if it trusts its wheels: every 0.5 m step adds a
# small heading error (one wheel is slightly bigger), so the route slowly bends.
drift_poses = [true_poses[0]]
for (x0, y0, h0), (x1, y1, h1) in zip(true_poses[:-1], true_poses[1:]):
    bx, by, bh = drift_poses[-1]
    bh = bh + (h1 - h0) + 0.006 + rng.normal(0, 0.004)    # turn as told, plus a small error
    step = np.hypot(x1 - x0, y1 - y0)
    drift_poses.append((bx + step * np.cos(bh), by + step * np.sin(bh), bh))
gap = np.hypot(true_poses[-1][0] - drift_poses[-1][0], true_poses[-1][1] - drift_poses[-1][1])
print(f"at the end, the wheel-based position is {gap:.2f} m away from the truth")

# %%
# Voting. hits counts "a beam stopped here", passes counts "a beam went through".
# Each hit adds +0.85 to the cell's score and each pass adds -0.4 (these
# numbers are the log-odds of a hit and a pass; see the notes).
L_HIT, L_PASS = 0.85, -0.4


def build_map(poses, scans):
    hits = np.zeros((SIZE, SIZE))
    passes = np.zeros((SIZE, SIZE))
    for (x, y, heading), distances in zip(poses, scans):
        for a, r in zip(ANGLES, distances):
            end = cell(x + r * np.cos(heading + a), y + r * np.sin(heading + a))
            passed = {cell(x + d * np.cos(heading + a), y + d * np.sin(heading + a))
                      for d in np.arange(0, r, RES / 2)} - {end}
            for row, col in passed:
                if 0 <= row < SIZE and 0 <= col < SIZE:
                    passes[row, col] += 1
            if r < MAX_RANGE and 0 <= end[0] < SIZE and 0 <= end[1] < SIZE:
                hits[end] += 1
    return hits, passes


scans = [scan(x, y, h) for x, y, h in true_poses]           # what the sensor really measured
hits, passes = build_map(true_poses, scans)
score = L_HIT * hits + L_PASS * passes
probability = 1 / (1 + np.exp(-score))                    # turn the score into a probability

# %%
# Four cells, step by step: a wall, open floor, the edge of the box (where
# noisy beams disagree) and the inside of the box (no beam ever got there).
print("\ncell                  hits  passes   score  P(occupied)")
for name, (x, y) in [("inner wall", (5.9, 5.3)), ("open floor", (4.1, 3.1)),
                     ("edge of the box", (7.1, 2.9)), ("inside the box", (7.1, 2.1))]:
    rc = cell(x, y)
    print(f"{name:16} {str(rc):>8} {hits[rc]:4.0f} {passes[rc]:6.0f} {score[rc]:7.2f}  {probability[rc]:9.3f}")


# %%
# How good is each map? Count the cells the map has an opinion on.
def report(name, score):
    occupied, free = score > 0.5, score < -0.5
    known = occupied | free
    agree = (occupied == world)[known].mean()
    print(f"{name:26} occupied {occupied.sum():4d}, free {free.sum():4d}, unknown {(~known).sum():4d}, "
          f"matches the true world: {agree:.1%}")


print()
report("map from true positions", score)
drift_hits, drift_passes = build_map(drift_poses, scans)  # same scans, drawn from the wrong places
drift_score = L_HIT * drift_hits + L_PASS * drift_passes
report("map from drifting positions", drift_score)

# %%
# Draw the true world and the two maps (black = occupied, white = free, grey = unknown).
fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
ext = [0, SIZE * RES, 0, SIZE * RES]
tx, ty, _ = np.array(true_poses).T
dx, dy, _ = np.array(drift_poses).T
axes[0].imshow(world, origin="lower", cmap="Greys", extent=ext)
axes[0].plot(tx, ty, "b.-", ms=4, label="route")
axes[0].set_title("True world (never seen)")
axes[1].imshow(1 / (1 + np.exp(-score)), origin="lower", cmap="Greys", vmin=0, vmax=1, extent=ext)
axes[1].plot(tx, ty, "b.", ms=3)
axes[1].set_title("Map from true positions")
axes[2].imshow(1 / (1 + np.exp(-drift_score)), origin="lower", cmap="Greys", vmin=0, vmax=1, extent=ext)
axes[2].plot(dx, dy, "r.", ms=3, label="where the robot thinks it was")
axes[2].plot(tx, ty, "b.", ms=2, alpha=0.4, label="where it really was")
axes[2].set_title("Map from drifting positions")
axes[2].legend(loc="lower left", fontsize=7)
axes[0].legend(loc="lower left", fontsize=7)
fig.tight_layout()
fig.savefig("occupancy_grid.png", dpi=100)  # script-only

# %%
# Try: make the drift bigger (0.006 -> 0.02) or smaller (0.001). How quickly
# does the second map fall apart? Then change L_PASS to -0.1: what happens to
# the free cells, and why?
