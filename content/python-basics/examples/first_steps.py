# First steps: a tiny grade book
# The Python that every example in this course is built from: values,
# variables, print, lists, for loops and if. Run one cell at a time and read
# its output before you go on.

# %%
# A value can be a whole number (int), a number with a decimal point (float)
# or a piece of text in quotes (str). A variable is a name for a value.
name = "Mina"
age = 20
height = 1.62
print(name, age, height)
print(type(name), type(age), type(height))

# %%
# Arithmetic works like a calculator.
print(7 + 3, 7 - 3, 7 * 3, 7 / 3)
# // drops the remainder, % keeps only the remainder, ** means "to the power of".
print(7 // 3, 7 % 3, 7 ** 2)

# "=" means "store", not "is equal to": Python works out the right-hand side
# first, then stores the result under the name on the left.
count = 0
count = count + 1
count = count + 1
print("count:", count)

# %%
# An f-string puts values inside text: write f before the quotes and each value in {}.
print(f"{name} is {age} years old and {height} m tall.")
print(f"7 / 3 = {7 / 3:.2f}")

# %%
# A list keeps several values in order, inside square brackets.
scores = [72, 95, 58, 84, 66]
print("scores:", scores)
print("how many:", len(scores))

# Positions (indexes) start at 0. Negative positions count from the end.
print("first:", scores[0], " second:", scores[1], " last:", scores[-1])

# A slice [start:stop] takes the items from start up to, but not including, stop.
print("first three:", scores[0:3])

# A list can grow.
scores.append(90)
print("after append:", scores)

# %%
# A for loop repeats the indented lines once for each item of the list.
total = 0
for s in scores:
    total = total + s
    print(f"  added {s:3d} -> running total {total}")
average = total / len(scores)
print(f"average: {average:.1f}")

# Python has built-in helpers for the common cases.
print("sum:", sum(scores), " max:", max(scores), " min:", min(scores))

# %%
# if / elif / else chooses ONE branch: the first condition that is True wins.
for s in scores:
    if s >= 90:
        grade = "A"
    elif s >= 70:
        grade = "B"
    else:
        grade = "C"
    print(f"{s:3d} -> {grade}")

# %%
# range(n) counts 0, 1, ..., n-1. Use it to number things, or to visit two
# lists at the same position.
names = ["Ana", "Ben", "Chae", "Dev", "Eun", "Fay"]
passed = 0
for i in range(len(names)):
    if scores[i] >= 60:
        result = "pass"
        passed = passed + 1
    else:
        result = "fail"
    print(f"{i}  {names[i]:5} {scores[i]:3d}  {result}")
print(f"{passed} of {len(names)} students passed")

# %%
# Two shortcuts you will meet in later chapters.
# zip walks through two lists side by side, one pair at a time:
for n, s in zip(names, scores):
    if s == max(scores):
        print("top student:", n, s)

# A list comprehension builds a new list in one line:
curved = [s + 5 for s in scores]
print("curved scores:", curved)

# %%
# Try: add a seventh student to both lists and run the cells again.
# Change the pass mark from 60 to 70 — who fails now? Predict first, then run.
