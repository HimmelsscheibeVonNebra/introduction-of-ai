# Learning a rule from examples
# Will a student pass? A rule written by hand ("you need 8 hours of study")
# versus a rule learned from data: try every threshold and keep the one that
# makes the fewest mistakes on past students. Then test both on new students.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt

# Past students: (hours studied per week, passed? 1 = yes, 0 = no)
train = [(1.0, 0), (2.0, 0), (2.5, 0), (3.0, 0), (4.0, 0), (4.5, 1),
         (5.0, 0), (6.0, 1), (6.5, 1), (7.0, 1), (8.0, 1), (9.5, 1)]
# New students the rule has never seen
test = [(1.5, 0), (3.5, 0), (4.8, 0), (5.0, 1), (5.5, 1), (6.0, 1), (7.5, 1), (8.5, 1)]


def predict(hours, threshold):
    # The rule: "pass if hours >= threshold".
    if hours >= threshold:
        return 1
    return 0


def mistakes(data, threshold):
    # How many students does this rule get wrong?
    return sum(1 for hours, passed in data if predict(hours, threshold) != passed)


# %%
# A rule written by hand: a teacher's guess.
guess = 8.0
print(f"teacher's rule (pass if hours >= {guess}): {mistakes(train, guess)} mistakes on {len(train)} past students")

# %%
# A rule learned from data. The "hypothesis space" is every threshold from
# 0 to 10 in steps of 0.5. Learning = try them all and keep the best.
candidates = [step / 2 for step in range(0, 21)]
for t in candidates:
    print(f"threshold {t:4.1f}: mistakes = {mistakes(train, t)}")
best = min(candidates, key=lambda t: mistakes(train, t))
print(f"learned rule: pass if hours >= {best}  (mistakes = {mistakes(train, best)})")

# %%
# The real question: how well do the rules do on NEW students?
for name, t in [("teacher's rule", guess), ("learned rule", best)]:
    correct = len(test) - mistakes(test, t)
    print(f"{name:15} correct on new students: {correct} of {len(test)}")

# %%
# A "memoriser" stores every past student exactly. It is perfect on the past,
# but it has no answer for hours it has never seen: it cannot generalise.
memory = dict(train)
right_past = sum(1 for hours, passed in train if memory[hours] == passed)
print(f"memoriser on past students: {right_past} of {len(train)} correct")
for hours, passed in test:
    answer = memory.get(hours, "no idea")
    print(f"  new student, {hours} hours: memoriser says {answer}, truth {passed}")

# %%
# Draw the students on a line, with both rules.
fig, ax = plt.subplots(figsize=(7, 2.2))
for data, y, name in [(train, 1, "past"), (test, 0, "new")]:
    xs = [h for h, p in data]
    colors = ["tab:green" if p == 1 else "tab:red" for h, p in data]
    ax.scatter(xs, [y] * len(xs), c=colors, s=60, edgecolor="k", zorder=3)
ax.axvline(best, color="tab:blue", lw=2, label=f"learned: {best} h")
ax.axvline(guess, color="gray", ls="--", lw=2, label=f"teacher: {guess} h")
ax.set_yticks([0, 1], ["new students", "past students"])
ax.set_ylim(-0.6, 1.6)
ax.set_xlabel("hours studied per week (green = passed, red = failed)")
ax.set_xlim(0.5, 13)
ax.legend(loc="center right", fontsize=8)
fig.tight_layout()
fig.savefig("threshold.png", dpi=110)  # script-only
# notebook-only: plt.show()

# %%
# Try: add the past student (5.5, 0) to train. Which threshold is learned now,
# and how does it do on the new students?
