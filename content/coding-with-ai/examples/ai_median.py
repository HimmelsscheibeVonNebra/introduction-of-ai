# Code that looks right
# Suppose a coding assistant wrote this function when asked for "a function
# that returns the median of a list of numbers". It is short, readable and
# passes the test it came with. Is it correct?

# %%
# The assistant's function. The median is the middle value of the sorted list.
def median(values):
    values = sorted(values)         # a sorted copy, smallest first
    middle = len(values) // 2       # // divides and throws away the remainder
    return values[middle]


# The test that came with it. `assert` stops the program if the claim is false,
# so reaching the print line means the test passed.
assert median([3, 1, 2]) == 2
print("the provided test passes")

# %%
# Now the tests YOU would write. Think about edge cases: an even number of
# values, a single value, negative numbers, and two values.
# Each case is a pair: (the input list, the answer we expect).
cases = [
    ([3, 1, 2], 2),
    ([5], 5),
    ([4, 1, 3, 2], 2.5),      # even length: the average of the two middle values
    ([-5, -1, -3], -3),
    ([10, 20], 15),
]
for values, expected in cases:
    got = median(values)
    if got == expected:
        mark = "ok  "
    else:
        mark = "FAIL"
    print(f"{mark} median({values}) = {got}, expected {expected}")

# %%
# And the empty list? There is no middle value. The function crashes with an
# error message that does not explain the real problem.
try:
    median([])
except Exception as error:
    print("median([]) raised", type(error).__name__, "-", error)

# %%
# A fixed version: averages the two middle values for even lengths, and
# explains clearly what is wrong with an empty list.
def median_fixed(values):
    if len(values) == 0:
        raise ValueError("median() of an empty list is undefined")
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


for values, expected in cases:
    assert median_fixed(values) == expected, values
print("median_fixed passes all cases")

try:
    median_fixed([])
except ValueError as error:
    print("median_fixed([]) raised ValueError -", error)

# %%
# Try: add the case ([1, 2, 3, 4, 5, 6], 3.5) to `cases`. Before you run it,
# write down what median() and median_fixed() will return.
