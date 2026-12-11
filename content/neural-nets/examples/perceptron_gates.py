# Perceptrons as logic gates
# A perceptron multiplies each input by a weight, adds everything up with a
# bias, and answers 1 if the total is above 0. With hand-picked numbers it
# becomes AND, OR or NAND. No single perceptron can do XOR, but two layers can.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np

# %%
# A neuron is a weighted vote. Should we go on a picnic today?
# Each fact is 1 (yes) or 0 (no). Each weight says how much that fact matters.
# The bias is how hard we are to convince: a negative bias means "needs a lot of votes".
weights = {"sunny": 3.0, "free time": 2.0, "friends come": 1.0}
bias = -4.0
days = {"Saturday": {"sunny": 1, "free time": 1, "friends come": 0},
        "Sunday": {"sunny": 0, "free time": 1, "friends come": 1}}
for day, facts in days.items():
    total = bias
    for fact, value in facts.items():
        total = total + weights[fact] * value      # add this fact's vote
    print(f"{day}: total = {total:+.1f} -> {'go' if total > 0 else 'stay home'}")


def perceptron(x1, x2, w1, w2, b):
    # weighted sum of the inputs, plus the bias
    total = w1 * x1 + w2 * x2 + b
    # step function: answer 1 if the total is above 0, otherwise 0
    return 1 if total > 0 else 0


# The four possible inputs of a gate with two inputs
inputs = [(0, 0), (0, 1), (1, 0), (1, 1)]

# %%
# Weights and bias chosen by hand for three gates: (w1, w2, b)
gates = {
    "AND": (0.5, 0.5, -0.7),
    "OR": (0.5, 0.5, -0.2),
    "NAND": (-0.5, -0.5, 0.7),
}
for name, (w1, w2, b) in gates.items():
    print(f"{name}: w1 = {w1}, w2 = {w2}, b = {b}")
    for x1, x2 in inputs:
        total = w1 * x1 + w2 * x2 + b
        print(f"  input ({x1}, {x2})   total = {total:+.1f}   answer = {perceptron(x1, x2, w1, w2, b)}")

# %%
# Can ANY single perceptron do XOR? Try every weight and bias from -1.0 to 1.0
# in steps of 0.1: 21 x 21 x 21 = 9,261 different perceptrons per gate.
values = np.round(np.arange(-1.0, 1.01, 0.1), 1)
targets = {"AND": [0, 0, 0, 1], "OR": [0, 1, 1, 1], "NAND": [1, 1, 1, 0], "XOR": [0, 1, 1, 0]}
for name, target in targets.items():
    count = 0
    for w1 in values:
        for w2 in values:
            for b in values:
                answers = [perceptron(x1, x2, w1, w2, b) for x1, x2 in inputs]
                if answers == target:
                    count += 1
    print(f"{name:4}: {count:4} of {len(values) ** 3} perceptrons get all four inputs right")

# %%
# Two layers: first NAND and OR side by side, then AND of their two answers.
print("x1 x2 | NAND OR | XOR")
for x1, x2 in inputs:
    s1 = perceptron(x1, x2, *gates["NAND"])
    s2 = perceptron(x1, x2, *gates["OR"])
    y = perceptron(s1, s2, *gates["AND"])
    print(f" {x1}  {x2} |   {s1}   {s2} |  {y}")

# %%
# Picture: each perceptron draws one straight line, w1*x1 + w2*x2 + b = 0.
# Filled dots should answer 1, hollow dots 0.
fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
line_x = np.array([-0.5, 1.5])
panels = [("AND", ["AND"], targets["AND"]), ("OR", ["OR"], targets["OR"]),
          ("NAND", ["NAND"], targets["NAND"]), ("XOR: needs two lines", ["NAND", "OR"], targets["XOR"])]
for ax, (title, lines, target) in zip(axes, panels):
    for (x1, x2), t in zip(inputs, target):
        ax.scatter(x1, x2, s=140, color="tab:blue" if t == 1 else "white",
                   edgecolors="tab:blue", linewidths=2, zorder=3)
    for gate in lines:
        w1, w2, b = gates[gate]
        ax.plot(line_x, -(w1 * line_x + b) / w2, color="tab:orange", lw=2)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.5, 1.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title(title)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("gates.png", dpi=100)  # script-only

# %%
# Try: change the bias of AND from -0.7 to -0.2. Which gate do you get now?
# Try: find weights and a bias for NOR (answer 1 only when both inputs are 0).
