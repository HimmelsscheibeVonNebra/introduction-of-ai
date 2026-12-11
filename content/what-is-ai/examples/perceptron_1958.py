# The perceptron and the first AI winter
# Frank Rosenblatt's perceptron (1958) learned simple rules from examples.
# Minsky and Papert (1969) showed that one perceptron can never learn the
# rule called XOR. Watch both results happen, then see why in a picture.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt

# The four possible inputs: two switches, each off (0) or on (1).
INPUTS = [(0, 0), (0, 1), (1, 0), (1, 1)]

# Three rules to learn. Each list holds the right answer for the four inputs above.
#   AND: 1 only if both switches are on
#   OR:  1 if at least one switch is on
#   XOR: 1 if exactly one switch is on
RULES = {
    "AND": [0, 0, 0, 1],
    "OR": [0, 1, 1, 1],
    "XOR": [0, 1, 1, 0],
}


# %%
# The perceptron: multiply each input by its weight, add the bias, and
# answer 1 ("fire") if the total is above 0. Otherwise answer 0.
def perceptron(x1, x2, w1, w2, b):
    total = w1 * x1 + w2 * x2 + b
    if total > 0:
        return 1
    return 0


# Rosenblatt's learning rule. Go through the four examples. After every
# mistake, nudge the weights a little in the direction that would have helped.
# One pass through all four examples is called a round (or an "epoch").
def train(answers, rounds=20, step=0.1):
    w1, w2, b = 0.0, 0.0, 0.0
    for round_number in range(1, rounds + 1):
        mistakes = 0
        for (x1, x2), answer in zip(INPUTS, answers):
            error = answer - perceptron(x1, x2, w1, w2, b)
            if error != 0:
                w1 = w1 + step * error * x1
                w2 = w2 + step * error * x2
                b = b + step * error
                mistakes = mistakes + 1
        if mistakes == 0:
            return w1, w2, b, round_number
    return w1, w2, b, None


# %%
# Train one perceptron for each rule and check its answers.
learned = {}
for name, answers in RULES.items():
    w1, w2, b, rounds_needed = train(answers)
    learned[name] = (w1, w2, b, rounds_needed)
    predictions = []
    for x1, x2 in INPUTS:
        predictions.append(perceptron(x1, x2, w1, w2, b))
    print(f"{name}: right answers {answers}, perceptron says {predictions}")
    print(f"     weights w1 = {w1:.1f}, w2 = {w2:.1f}, bias b = {b:.1f}")
    if rounds_needed is None:
        print("     FAILED: still making mistakes after 20 rounds")
    else:
        print(f"     learned in {rounds_needed} rounds")

# %%
# A picture. For each rule we ask the perceptron about many points between
# the four corners and colour each point by its answer (orange = 1, blue = 0).
# The border between the colours is always one straight line.
grid = [i / 20 for i in range(-10, 31)]          # -0.5, -0.45, ..., 1.5
fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
for ax, name in zip(axes, RULES):
    w1, w2, b, rounds_needed = learned[name]
    xs, ys, colours = [], [], []
    for gx in grid:
        for gy in grid:
            xs.append(gx)
            ys.append(gy)
            colours.append("#ffc078" if perceptron(gx, gy, w1, w2, b) == 1 else "#bac8ff")
    ax.scatter(xs, ys, c=colours, s=30, marker="s", linewidths=0)
    for (x1, x2), answer in zip(INPUTS, RULES[name]):
        ax.scatter([x1], [x2], s=220, c="tab:red" if answer == 1 else "white",
                   edgecolors="black", zorder=3)
        ax.annotate(str(answer), (x1, x2), ha="center", va="center", fontsize=10,
                    color="white" if answer == 1 else "black", zorder=4)
    if rounds_needed is None:
        ax.set_title(f"{name}: never learned")
    else:
        ax.set_title(f"{name}: learned in {rounds_needed} rounds")
    ax.set_xlabel("switch 1 (x1)")
    ax.set_ylabel("switch 2 (x2)")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.5, 1.5)
    ax.set_aspect("equal")
fig.suptitle("Orange area: perceptron says 1.  Red circle: the right answer is 1.", fontsize=10)
fig.tight_layout()
fig.savefig("perceptron_lines.png", dpi=110)  # script-only

# %%
# Try: add a fourth rule, NAND (the opposite of AND): "NAND": [1, 1, 1, 0].
# Will the perceptron learn it? Decide first by imagining one straight line
# that puts the red circles on one side, then run the cells again.
