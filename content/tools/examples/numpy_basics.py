# NumPy in ten minutes
# A table of student scores: arrays and their shape, picking out cells,
# summing along an axis, broadcasting, and random numbers you can repeat.

# %%
import numpy as np

# A Python list and a NumPy array look alike, but they do maths differently.
marks_list = [70, 80, 90]
marks = np.array(marks_list)
print("list  * 2:", marks_list * 2)
print("array * 2:", marks * 2)
print("array + 5:", marks + 5)

# %%
# A class of 5 students with 3 assignments each: one row per student,
# one column per assignment.
scores = np.array([
    [78, 85, 92],
    [64, 70, 58],
    [90, 95, 88],
    [55, 80, 72],
    [83, 77, 91],
])
print(scores)
print("shape:", scores.shape, " dtype:", scores.dtype, " ndim:", scores.ndim)

# %%
# Indexing and slicing: [row, column], both counted from 0.
print("student 0, all assignments:", scores[0])
print("student 3, assignment 1:   ", scores[3, 1])
print("assignment 2, all students:", scores[:, 2])
print("students 1-2, assignments 0-1:\n", scores[1:3, :2])

# %%
# A comparison gives a table of True/False values (a "mask") ...
above = scores > 85
print(above)
# ... and the mask picks out the cells where it is True.
print("scores above 85:", scores[above])
print("how many:", above.sum())

# %%
# Reductions along an axis. axis=0 runs down the rows and gives one result per
# column (per assignment); axis=1 runs along each row and gives one result per
# row (per student).
print("assignment 0 by hand:", (78 + 64 + 90 + 55 + 83) / 5)
print("mean per assignment:", scores.mean(axis=0).round(1))
print("mean per student:   ", scores.mean(axis=1).round(1))
print("best student (row number):", scores.mean(axis=1).argmax())

# %%
# Broadcasting: an operation between a (5, 3) array and a (3,) array stretches
# the smaller one across every row, so no loop is needed.
mean = scores.mean(axis=0)
std = scores.std(axis=0)
z = (scores - mean) / std
print("shapes:", scores.shape, mean.shape, z.shape)
print("std per assignment:", std.round(2))
print("standardised scores (z):\n", z.round(2))
print("column means are now ~0:", np.allclose(z.mean(axis=0), 0))
print("column stds are now ~1: ", np.allclose(z.std(axis=0), 1))

# %%
# Reproducible randomness: create a random-number generator with a seed.
rng = np.random.default_rng(seed=42)
print("seed 42:      ", rng.integers(0, 100, size=5))
rng = np.random.default_rng(seed=42)
print("seed 42 again:", rng.integers(0, 100, size=5))

# %%
# Try: find each student's best score and which assignment it was (max and
# argmax with axis=1). Then change the seed to 7 and run the last cell twice.
