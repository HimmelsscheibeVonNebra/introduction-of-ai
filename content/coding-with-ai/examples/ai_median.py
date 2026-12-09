# Code that looks right
# Suppose a coding assistant wrote this function when asked for "a function
# that returns the median of a list of numbers". It is short, readable and
# passes the test it came with. Is it correct?

# %%
def median(values):
    """Return the median of a list of numbers."""
    values = sorted(values)
    middle = len(values) // 2
    return values[middle]


# The test that came with it:
assert median([3, 1, 2]) == 2
print("the provided test passes")

# %%
# Now write the tests YOU would write. Think about edge cases:
# even length, one element, empty list, negative numbers, unsorted input,
# and whether the caller's list gets changed.
cases = [
    ([3, 1, 2], 2),
    ([5], 5),
    ([4, 1, 3, 2], 2.5),      # even length: average of the two middle values
    ([-5, -1, -3], -3),
    ([10, 20], 15),
]
for values, expected in cases:
    got = median(values)
    mark = "ok  " if got == expected else "FAIL"
    print(f"{mark} median({values}) = {got}  expected {expected}")

# %%
try:
    median([])
except Exception as error:
    print("median([]) raised", type(error).__name__, "-", error)

# %%
# A fixed version: handles even lengths and gives a clear error for [].
def median_fixed(values):
    if not values:
        raise ValueError("median() of an empty list is undefined")
    ordered = sorted(values)              # sorted() leaves the caller's list alone
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


for values, expected in cases:
    assert median_fixed(values) == expected, values
print("median_fixed passes all cases")
