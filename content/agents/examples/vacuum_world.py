# The vacuum world, step by step
# The classic two-square world from Russell & Norvig. Squares A and B are
# each Clean or Dirty. The agent sees only the square it is standing on, and
# can move Left, move Right or Suck. We run two agents and print every step.

# %%
# The environment's job: carry out the agent's action, then report where the
# agent is now. `world` is a dictionary such as {"A": "Dirty", "B": "Clean"}.
def environment_step(world, location, action):
    if action == "Suck":
        world[location] = "Clean"
    elif action == "Right":
        location = "B"
    elif action == "Left":
        location = "A"
    return location   # the action "NoOp" (do nothing) changes nothing


# Run an agent for a few steps. At each step the agent receives a percept
# (where am I, and is my square dirty?), chooses an action, and the
# environment carries it out. Both squares start dirty; the agent starts at A.
def run(agent, steps=6):
    world = {"A": "Dirty", "B": "Dirty"}
    location = "A"
    for t in range(1, steps + 1):
        percept = (location, world[location])
        action = agent(percept)
        location = environment_step(world, location, action)
        print(f"step {t}: sees {percept} -> {action} -> world {world}, agent at {location}")


# %%
# Agent 1, a simple reflex agent: the action depends ONLY on what it sees now.
def reflex_agent(percept):
    location, status = percept
    if status == "Dirty":
        return "Suck"
    if location == "A":
        return "Right"
    return "Left"


print("Simple reflex agent")
run(reflex_agent)

# %%
# Agent 2, a model-based reflex agent. It also keeps a memory (its "model"
# of the world): the last status it saw for each square.
memory = {}


def model_based_agent(percept):
    location, status = percept
    memory[location] = status
    if status == "Dirty":
        memory[location] = "Clean"     # it will be clean after sucking
        return "Suck"
    other = "B" if location == "A" else "A"
    if memory.get(other) == "Clean":
        return "NoOp"                  # both squares known to be clean: rest
    if location == "A":
        return "Right"
    return "Left"


print("Model-based reflex agent")
run(model_based_agent)

# %%
# Try: inside run(), start from world = {"A": "Clean", "B": "Dirty"}. How many
# steps does each agent need to clean up? (Run the memory = {} line again
# before you rerun the model-based agent, so that it starts with no memory.)
