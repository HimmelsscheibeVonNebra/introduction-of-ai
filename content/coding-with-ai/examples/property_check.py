# Let the computer find the bug: property-based checking
# Instead of guessing test cases by hand, generate thousands of random inputs
# and compare against something you trust (here, Python's statistics module).
# When a check fails, shrink the input to the smallest one that still fails.

# %%
import random
import statistics


def median(values):                       # the generated version again
    values = sorted(values)
    return values[len(values) // 2]


def find_counterexample(func, reference, trials=1000, seed=7):
    rng = random.Random(seed)
    for _ in range(trials):
        values = [rng.randint(-20, 20) for _ in range(rng.randint(1, 8))]
        if func(values) != reference(values):
            return values
    return None


def shrink(func, reference, values):
    """Make a failing input simpler while it keeps failing:
    drop elements (one or two at a time) and move numbers toward 0."""
    def fails(v):
        return bool(v) and func(v) != reference(v)

    changed = True
    while changed:
        changed = False
        candidates = []
        n = len(values)
        candidates += [values[:i] + values[i + 1:] for i in range(n)]
        candidates += [values[:i] + values[i + 1:j] + values[j + 1:]
                       for i in range(n) for j in range(i + 1, n)]
        candidates += [values[:i] + [values[i] // 2] + values[i + 1:]
                       for i in range(n) if values[i] not in (0, -1)]
        for smaller in candidates:
            if fails(smaller):
                values, changed = smaller, True
                break
    return values


# %%
bad = find_counterexample(median, statistics.median)
print("random counterexample: ", bad)
small = shrink(median, statistics.median, bad)
print("shrunk counterexample: ", small)
print(f"median({small}) = {median(small)}, but statistics.median gives {statistics.median(small)}")

# %%
# A second property that needs no reference implementation at all:
# "the median does not change if you shuffle the input."
def shuffle_invariant(func, trials=1000, seed=2):
    rng = random.Random(seed)
    for _ in range(trials):
        values = [rng.randint(-20, 20) for _ in range(rng.randint(1, 8))]
        shuffled = values[:]
        rng.shuffle(shuffled)
        if func(values) != func(shuffled):
            return values
    return None


print("shuffle property violated by:", shuffle_invariant(median))

# %%
# The buggy median passes the shuffle property -- it is consistently wrong.
# One property is never enough. Which other properties should a median have?
# (Hints: min <= median <= max; adding a constant to every value...)
