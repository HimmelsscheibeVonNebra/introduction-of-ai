# Why vectorised code is faster
# Compute the distance from 200,000 points to one query point, first with a
# Python loop, then with one NumPy expression. (k-nearest neighbours in
# Chapter 13 does exactly this.) Your timings will differ from the ones shown.

# %%
import math
import time

import numpy as np

rng = np.random.default_rng(0)
points = rng.random((200_000, 2))
query = np.array([0.5, 0.5])

# %%
start = time.perf_counter()
loop_result = []
for x, y in points.tolist():
    loop_result.append(math.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2))
loop_time = time.perf_counter() - start

start = time.perf_counter()
vec_result = np.sqrt(((points - query) ** 2).sum(axis=1))
vec_time = time.perf_counter() - start

print(f"Python loop: {loop_time * 1000:8.1f} ms")
print(f"NumPy:       {vec_time * 1000:8.1f} ms")
print(f"speed-up:    {loop_time / vec_time:8.0f}x")
print("same answer:", np.allclose(loop_result, vec_result))

# %%
# The nearest point, without any loop:
i = vec_result.argmin()
print("nearest point:", points[i].round(4), " distance:", round(float(vec_result[i]), 6))

# %%
# Why: the loop runs the Python interpreter 200,000 times. The NumPy line
# runs a few compiled loops in C over contiguous memory. Deep-learning
# frameworks take the same idea further and run it on a GPU (Chapter 37).
