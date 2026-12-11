# Let the computer find the bug: property-based checking
# Instead of guessing test cases by hand, make a thousand random lists and
# compare the answers with something we trust (Python's statistics module).
# When a list fails, shrink it to the smallest list that still fails.

# %%
import random
import statistics


# The assistant's median again (it is wrong for lists of even length).
def median(values):
    values = sorted(values)
    return values[len(values) // 2]


# A list "fails" if it is not empty and our median disagrees with the trusted one.
def fails(values):
    return len(values) > 0 and median(values) != statistics.median(values)


# Make a random list: 1 to 8 whole numbers, each between -20 and 20.
def random_list():
    length = random.randint(1, 8)
    values = []
    for _ in range(length):
        values.append(random.randint(-20, 20))
    return values


# %%
# Step 1: try up to 1000 random lists and stop at the first one that fails.
random.seed(7)
counterexample = None
for attempt in range(1000):
    values = random_list()
    if fails(values):
        counterexample = values
        break
print("random counterexample:", counterexample)

# %%
# Step 2: shrink it. Make the failing list simpler while it keeps failing:
#   (a) remove one number, (b) remove two numbers, (c) move one number
#   halfway toward 0. Take the first simpler list that still fails, repeat.
# (// rounds down, so -1 // 2 is still -1: 0 and -1 cannot get any closer to 0.)
def shrink(values):
    changed = True
    while changed:
        changed = False
        n = len(values)
        candidates = []
        for i in range(n):
            candidates.append(values[:i] + values[i + 1:])
        for i in range(n):
            for j in range(i + 1, n):
                candidates.append(values[:i] + values[i + 1:j] + values[j + 1:])
        for i in range(n):
            if values[i] not in (0, -1):
                candidates.append(values[:i] + [values[i] // 2] + values[i + 1:])
        for smaller in candidates:
            if fails(smaller):
                values = smaller
                changed = True
                break
    return values


small = shrink(counterexample)
print("shrunk counterexample:", small)
print(f"median({small}) = {median(small)}, but statistics.median gives {statistics.median(small)}")

# %%
# Step 3: a property that needs no trusted answer at all:
# "shuffling a list must not change its median".
random.seed(2)
violation = None
for attempt in range(1000):
    values = random_list()
    shuffled = values[:]              # a copy of the list
    random.shuffle(shuffled)
    if median(values) != median(shuffled):
        violation = values
        break
print("shuffle property violated by:", violation)

# %%
# The buggy median passes the shuffle test: it is wrong, but wrong in the
# same way every time. Passing one property check proves very little.

# %%
# Try: check two more properties on 1000 random lists:
#   min(v) <= median(v) <= max(v),   and   median(v + 5 on every number) == median(v) + 5.
# Predict first: which one will catch the bug?
