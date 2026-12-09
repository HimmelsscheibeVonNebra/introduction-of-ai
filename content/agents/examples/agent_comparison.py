# Which agent is rational? It depends on the performance measure
# Three agents in the vacuum world, each run from every possible start:
#   random       picks any action
#   reflex       sucks if dirty, otherwise moves to the other square
#   model-based  remembers what it has seen and stops when everything is clean
# Dirt can reappear: after each step, a clean square gets dirty with
# probability `regrow`.

# %%
import itertools
import random

ACTIONS = ["Left", "Right", "Suck", "NoOp"]


def random_agent(percept, memory):
    return random.choice(ACTIONS)


def reflex_agent(percept, memory):
    location, status = percept
    if status == "Dirty":
        return "Suck"
    return "Right" if location == "A" else "Left"


def model_based_agent(percept, memory):
    """Keeps an internal model: the last known status of each square."""
    location, status = percept
    memory[location] = status
    if status == "Dirty":
        memory[location] = "Clean"          # it will be clean after sucking
        return "Suck"
    other = "B" if location == "A" else "A"
    if memory.get(other) == "Clean":
        return "NoOp"                       # believes the job is done
    return "Right" if location == "A" else "Left"


def run(agent, world, location, steps, regrow, move_cost):
    world = dict(world)
    memory = {}
    score = 0.0
    for _ in range(steps):
        action = agent((location, world[location]), memory)
        if action == "Suck":
            world[location] = "Clean"
        elif action in ("Left", "Right"):
            location = "A" if action == "Left" else "B"
            score -= move_cost              # moving uses energy
        score += sum(s == "Clean" for s in world.values())  # +1 per clean square
        for sq in world:                    # dirt may come back
            if world[sq] == "Clean" and random.random() < regrow:
                world[sq] = "Dirty"
    return score


def evaluate(agent, regrow, move_cost, trials=200, steps=20):
    starts = list(itertools.product(["Clean", "Dirty"], ["Clean", "Dirty"], ["A", "B"]))
    total = 0.0
    for _ in range(trials):
        for a, b, loc in starts:
            total += run(agent, {"A": a, "B": b}, loc, steps, regrow, move_cost)
    return total / (trials * len(starts))


# %%
random.seed(0)
agents = {"random": random_agent, "reflex": reflex_agent, "model-based": model_based_agent}
settings = [
    ("static dirt, moves free", 0.0, 0.0),
    ("static dirt, moves cost 1", 0.0, 1.0),
    ("dirt regrows 10%, moves cost 1", 0.1, 1.0),
]

print(f"{'setting':<32}" + "".join(f"{name:>13}" for name in agents))
for label, regrow, move_cost in settings:
    row = [evaluate(agent, regrow, move_cost) for agent in agents.values()]
    print(f"{label:<32}" + "".join(f"{score:>13.1f}" for score in row))

# %%
# Read the table row by row:
# - When moving is free, reflex and model-based tie: extra movement costs nothing.
# - When moving costs energy, the reflex agent's endless shuttling drops it
#   below even the random agent. The model-based agent wins by stopping.
# - When dirt regrows, its belief "the other square is still clean" goes
#   stale and its lead shrinks. Try regrow = 0.3 and 0.5, then set
#   move_cost to 0.2. Which agent wins now, and why?
