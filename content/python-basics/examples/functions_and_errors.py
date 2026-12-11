# Functions, dictionaries and error messages
# Give a calculation a name with def, keep labelled values in a dictionary,
# borrow other people's code with import, and practise reading error messages.

# %%
# def makes a function: a named recipe. The name in brackets is its input (a
# parameter); return hands the result back to the line that called it.
def average(numbers):
    total = 0
    for x in numbers:
        total = total + x
    return total / len(numbers)


def grade(score):
    if score >= 90:
        return "A"
    elif score >= 70:
        return "B"
    else:
        return "C"


print(average([72, 95, 58]))
print(grade(95), grade(72), grade(58))

# %%
# A function can take several inputs. A parameter with a default value
# (pass_mark=60) may be left out by the caller.
def describe(name, score, pass_mark=60):
    if score >= pass_mark:
        return f"{name}: {score} ({grade(score)}, pass)"
    return f"{name}: {score} ({grade(score)}, fail)"


print(describe("Ana", 72))
print(describe("Ben", 72, pass_mark=80))

# %%
# A dictionary stores values under names (keys) instead of positions.
student = {"name": "Chae", "year": 2, "scores": [84, 91, 77]}
print(student["name"], student["scores"])

# Add a new key, change an existing value.
student["major"] = "AI"
student["year"] = 3
for key, value in student.items():
    print(f"  {key:7} -> {value}")
print("average:", average(student["scores"]))

# %%
# import borrows code that other people wrote. "as np" gives numpy a short name.
import math

import numpy as np

print(math.sqrt(16), round(math.pi, 4))
print(np.mean([84, 91, 77]))

# %%
# Error messages. When a line fails, Python stops and prints a report whose
# LAST line names the kind of error and what went wrong. Here each mistake sits
# inside try/except, which catches the error and prints that last line, so the
# cell runs to the end. In your own code you will not need try: just read the message.
try:
    print(stduent)
except NameError as error:
    print("NameError:", error)

try:
    print(average([]))
except ZeroDivisionError as error:
    print("ZeroDivisionError:", error)

marks = [72, 95, 58]
try:
    print(marks[3])
except IndexError as error:
    print("IndexError:", error)

try:
    print(student["email"])
except KeyError as error:
    print("KeyError:", error)

try:
    print("score: " + 95)
except TypeError as error:
    print("TypeError:", error)

# %%
# Each message points to its fix:
# NameError  -> check the spelling (we meant student);
# ZeroDivisionError -> an empty list has no average, so check for that first;
# IndexError -> a list of 3 has positions 0, 1, 2 only;
# KeyError   -> use a key the dictionary has, or add it first;
# TypeError  -> turn the number into text with str(), or use an f-string.
print("score: " + str(95), "|", f"score: {95}")

# %%
# Try: call describe() with your own name and score. Then make a mistake on
# purpose (for example, delete a closing bracket) and read the message.
