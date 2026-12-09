# NumPy in ten minutes
# Arrays, shapes, indexing and broadcasting -- the four ideas you will use in
# every chapter from here on.

# %%
import numpy as np

# A class of 5 students, 3 assignments each: rows = students, columns = assignments.
scores = np.array([
    [78, 85, 92],
    [64, 70, 58],
    [90, 95, 88],
    [55, 80, 72],
    [83, 77, 91],
])
print("shape:", scores.shape, " dtype:", scores.dtype, " ndim:", scores.ndim)

# %%
# Indexing and slicing: [row, column]
print("student 0, all assignments:", scores[0])
print("assignment 2, all students: ", scores[:, 2])
print("students 1-2, assignments 0-1:\n", scores[1:3, :2])

# Boolean masks select by condition.
print("scores above 85:", scores[scores > 85])

# %%
# Reductions along an axis: axis=0 goes down the rows, axis=1 across columns.
print("mean per assignment:", scores.mean(axis=0).round(1))
print("mean per student:   ", scores.mean(axis=1).round(1))

# %%
# Broadcasting: an operation between a (5, 3) array and a (3,) array
# stretches the smaller one across every row -- no loop needed.
mean = scores.mean(axis=0)            # shape (3,)
std = scores.std(axis=0)              # shape (3,)
z = (scores - mean) / std             # shape (5, 3)
print("standardised scores (z):\n", z.round(2))
print("each column now has mean ~0 and std ~1:",
      z.mean(axis=0).round(6), z.std(axis=0).round(6))

# %%
# Reproducible randomness: always create a generator with a seed.
rng = np.random.default_rng(seed=42)
print("same numbers every run:", rng.integers(0, 100, size=5))
