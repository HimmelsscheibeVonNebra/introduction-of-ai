# Which agent is rational? It depends on the performance measure
# Three vacuum agents, each scored from every possible start:
#   random       picks any action
#   reflex       sucks if dirty, otherwise moves to the other square
#   model-based  remembers what it has seen and rests when all is clean

# %%
import random

ACTIONS = ["Left", "Right", "Suck", "NoOp"]


# Each agent gets the percept and a memory it may use (only one of them does).
def random_agent(percept, memory):
    return random.choice(ACTIONS)


def reflex_agent(percept, memory):
    location, status = percept
    if status == "Dirty":
        return "Suck"
    if location == "A":
        return "Right"
    return "Left"


def model_based_agent(percept, memory):
    location, status = percept
    memory[location] = status
    if status == "Dirty":
        memory[location] = "Clean"     # it will be clean after sucking
        return "Suck"
    other = "B" if location == "A" else "A"
    if memory.get(other) == "Clean":
        return "NoOp"                  # believes the job is done
    if location == "A":
        return "Right"
    return "Left"


# %%
# The performance measure. After every step: +1 for each clean square,
# and minus `move_cost` for each move. Twenty steps with both squares clean
# would earn the best possible score, 2 x 20 = 40.
# Dirt may come back: after each step, every clean square turns dirty
# with probability `regrow` (0.1 means a 10% chance).
def run(agent, world, location, steps, regrow, move_cost):
    memory = {}                        # a fresh, empty memory for every run
    score = 0.0
    for _ in range(steps):
        action = agent((location, world[location]), memory)
        if action == "Suck":
            world[location] = "Clean"
        elif action == "Left" or action == "Right":
            location = "A" if action == "Left" else "B"
            score = score - move_cost
        for square in world:
            if world[square] == "Clean":
                score = score + 1
        for square in world:
            if world[square] == "Clean" and random.random() < regrow:
                world[square] = "Dirty"
    return score


# Every possible start: the status of A, the status of B, where the agent begins.
STARTS = [
    ("Clean", "Clean", "A"), ("Clean", "Clean", "B"),
    ("Clean", "Dirty", "A"), ("Clean", "Dirty", "B"),
    ("Dirty", "Clean", "A"), ("Dirty", "Clean", "B"),
    ("Dirty", "Dirty", "A"), ("Dirty", "Dirty", "B"),
]


# The average score over 200 rounds of all 8 starts (1600 runs of 20 steps).
def average_score(agent, regrow, move_cost, trials=200, steps=20):
    total = 0.0
    for _ in range(trials):
        for status_a, status_b, location in STARTS:
            world = {"A": status_a, "B": status_b}
            total = total + run(agent, world, location, steps, regrow, move_cost)
    return total / (trials * len(STARTS))


# %%
random.seed(0)   # fixed seed: the same "random" numbers every time we run this
agents = {"random": random_agent, "reflex": reflex_agent, "model-based": model_based_agent}
settings = [
    ("static dirt, moves free", 0.0, 0.0),
    ("static dirt, moves cost 1", 0.0, 1.0),
    ("dirt regrows 10%, moves cost 1", 0.1, 1.0),
]
print("average score (best possible: 40)")
for label, regrow, move_cost in settings:
    print(label)
    for name, agent in agents.items():
        print(f"   {name:12} {average_score(agent, regrow, move_cost):5.1f}")

# %%
# Read the results setting by setting:
# - When moving is free, reflex and model-based tie: extra moves cost nothing.
# - When moving costs energy, the reflex agent's endless shuttling drops it
#   below even the random agent. The model-based agent wins by resting.
# - When dirt regrows, the belief "the other square is still clean" goes
#   out of date, and the model-based agent's lead shrinks.

# %%
# Try: set regrow to 0.3 and to 0.5, then set move_cost to 0.2.
# Which agent wins now, and why?
