# Matrices: tables of numbers that move points
# A matrix is a rectangle of numbers. We use it in two ways: as a table of
# data, and as a machine that moves every point of a picture at once.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np

# Use 1: a matrix as a table of data. One row per student, one column per feature.
#                  slept studied coffee
data = np.array([[7, 3, 1],     # alice
                 [5, 6, 3],     # bob
                 [8, 2, 0]])    # chris
print("data:\n", data)
print("shape (rows, columns):", data.shape)
print("bob's row:", data[1])
print("the 'studied' column:", data[:, 1])

# %%
# Use 2: a matrix as a machine that moves points.
# Multiply a matrix by a point (x, y), step by step:
M = np.array([[2, 0],
              [0, 1]])
p = np.array([3, 4])
new_x = M[0, 0] * p[0] + M[0, 1] * p[1]     # first row  . point
new_y = M[1, 0] * p[0] + M[1, 1] * p[1]     # second row . point
print("by hand :", new_x, new_y)
print("by NumPy:", M @ p)

# %%
# Three machines:
stretch = np.array([[2.0, 0.0],      # x twice as wide
                    [0.0, 0.5]])     # y half as tall
rotate = np.array([[0.0, -1.0],      # turn 90 degrees
                   [1.0,  0.0]])     # counter-clockwise
shear = np.array([[1.0, 1.0],        # push the top
                  [0.0, 1.0]])       # to the right

# A little house: its corners, one point per column (2 rows x 6 columns).
house = np.array([[0, 2, 2, 1, 0, 0],
                  [0, 0, 2, 3, 2, 0]], dtype=float)
for name, m in [("stretch", stretch), ("rotate", rotate), ("shear", shear)]:
    print(f"{name:8} moves (2, 2) to {m @ np.array([2.0, 2.0])}")

# %%
# Order matters: "rotate, then stretch" is not "stretch, then rotate".
rotate_then_stretch = stretch @ rotate     # the right-hand matrix acts first
stretch_then_rotate = rotate @ stretch
print("rotate then stretch:\n", rotate_then_stretch)
print("stretch then rotate:\n", stretch_then_rotate)
print("same machine?", np.allclose(rotate_then_stretch, stretch_then_rotate))

# %%
# Draw the house before and after each machine.
pictures = [("original", house), ("stretch", stretch @ house), ("rotate", rotate @ house),
            ("shear", shear @ house), ("rotate, then stretch", rotate_then_stretch @ house),
            ("stretch, then rotate", stretch_then_rotate @ house)]
fig, axes = plt.subplots(2, 3, figsize=(9, 6))
for ax, (title, pts) in zip(axes.flat, pictures):
    ax.fill(house[0], house[1], color="lightgray")           # the original, for comparison
    ax.fill(pts[0], pts[1], color="tab:blue", alpha=0.6)
    ax.plot(pts[0, 3], pts[1, 3], "o", color="tab:red")     # the roof tip
    ax.set_title(title)
    ax.set_xlim(-6.5, 5)
    ax.set_ylim(-3, 5)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("matrices.png", dpi=100)  # script-only
