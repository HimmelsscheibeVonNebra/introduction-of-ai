# The vacuum world, step by step
# The classic two-square world from Russell & Norvig. Squares A and B can be
# clean or dirty; the agent perceives only its own square and can move Left,
# move Right or Suck. This file runs a simple reflex agent and prints every
# percept -> action -> new state.

# %%
def reflex_vacuum_agent(percept):
    """Simple reflex agent: the action depends ONLY on the current percept."""
    location, status = percept
    if status == "Dirty":
        return "Suck"
    return "Right" if location == "A" else "Left"


def step(world, location, action):
    """The environment: apply an action, return the new world and location."""
    world = dict(world)
    if action == "Suck":
        world[location] = "Clean"
    elif action == "Right":
        location = "B"
    elif action == "Left":
        location = "A"
    return world, location


# %%
world = {"A": "Dirty", "B": "Dirty"}
location = "A"

print(f"{'t':>2}  {'percept':<16} {'action':<6}  world after")
for t in range(1, 7):
    percept = (location, world[location])
    action = reflex_vacuum_agent(percept)
    world, location = step(world, location, action)
    print(f"{t:>2}  {str(percept):<16} {action:<6}  {world}  agent at {location}")

# %%
# Notice steps 4-6: both squares are clean, yet the agent keeps shuttling
# left and right. It has no memory, so it cannot know the job is done.
# The next example measures how much that costs.
