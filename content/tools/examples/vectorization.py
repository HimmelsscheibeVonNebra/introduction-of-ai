# Why vectorised code is faster
# Measure the distance from 200,000 points to one centre point, first with a
# Python loop, then with one NumPy expression. Finding the nearest points like
# this is the heart of k-nearest neighbours (Part 3). Your timings will differ.

# %%
import math
import time

import numpy as np

rng = np.random.default_rng(0)
points = rng.random((200_000, 2))
centre = np.array([0.5, 0.5])
print("points:", points.shape)
print("first three:\n", points[:3].round(3))

# %%
# One distance by hand, with Pythagoras: the square root of dx² + dy².
x, y = points[0]
d = math.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2)
print("distance of point 0:", round(d, 4))

# %%
# All 200,000 distances with a Python loop ...
start = time.perf_counter()
loop_result = []
for x, y in points.tolist():
    loop_result.append(math.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2))
loop_time = time.perf_counter() - start

# ... and with one NumPy expression: no loop in sight.
start = time.perf_counter()
vec_result = np.sqrt(((points - centre) ** 2).sum(axis=1))
vec_time = time.perf_counter() - start

print(f"Python loop: {loop_time * 1000:8.1f} ms")
print(f"NumPy:       {vec_time * 1000:8.1f} ms")
print(f"speed-up:    {loop_time / vec_time:8.0f}x")
print("same answers:", np.allclose(loop_result, vec_result))

# %%
# The nearest point, again without a loop: argmin gives the position of the smallest value.
i = vec_result.argmin()
print("nearest point:", points[i].round(4), " distance:", round(float(vec_result[i]), 6))

# %%
# Why: the loop asks the Python interpreter to handle the numbers one at a
# time, 200,000 times. The NumPy line runs a few loops written in C over
# numbers stored side by side in memory. Deep-learning frameworks take the same
# idea further and run it on a GPU (Part 6).

# %%
# Try: change 200_000 to 2_000_000. Does the speed-up stay about the same?
