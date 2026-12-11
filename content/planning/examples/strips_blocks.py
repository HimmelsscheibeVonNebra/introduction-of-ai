# A STRIPS planner for the blocks world
# A state is a set of true facts. An action has PRECONDITIONS (facts that must
# hold), an ADD list (facts it makes true) and a DELETE list (facts it makes
# false). The planner searches forward from the start state, breadth-first,
# for a sequence of actions whose result contains every goal fact.

# %%
from collections import deque
from itertools import permutations

# deque is a queue: add at one end, take from the other. permutations(list, 2)
# gives every ordered pair of different items, e.g. (A, B), (A, C), (B, A), ...
BLOCKS = ["A", "B", "C"]


# %%
# Write down every action that can be done with these blocks. Each action is
# (name, preconditions, add list, delete list), as in the by-hand example.
# The f-strings (text starting with f) fill the block names into the facts.
def make_actions(blocks):
    actions = []
    for x, y in permutations(blocks, 2):
        # move x from the table onto y
        actions.append((f"stack({x},{y})",
                        {f"clear({x})", f"clear({y})", f"ontable({x})"},
                        {f"on({x},{y})"},
                        {f"clear({y})", f"ontable({x})"}))
        # move x from y onto the table
        actions.append((f"unstack({x},{y})",
                        {f"clear({x})", f"on({x},{y})"},
                        {f"ontable({x})", f"clear({y})"},
                        {f"on({x},{y})"}))
    for x, y, z in permutations(blocks, 3):
        # move x from y directly onto z
        actions.append((f"move({x},{y},{z})",
                        {f"clear({x})", f"clear({z})", f"on({x},{y})"},
                        {f"on({x},{z})", f"clear({y})"},
                        {f"on({x},{y})", f"clear({z})"}))
    return actions


ACTIONS = make_actions(BLOCKS)


# %%
# Breadth-first search over states. The frontier is the queue of states still
# to explore. "parent" remembers, for every state reached, which state and
# which action led to it; we use it at the end to read the plan backwards.
def plan(start, goal):
    start = frozenset(start)               # a set that can be used as a dictionary key
    frontier = deque([start])
    parent = {start: None}
    while frontier:
        state = frontier.popleft()         # take the oldest waiting state
        if goal <= state:                  # every goal fact holds: done
            steps = []
            while parent[state] is not None:
                state, name = parent[state]
                steps.append(name)
            return steps[::-1], len(parent)    # [::-1] reverses the list
        for name, pre, add, delete in ACTIONS:
            if pre <= state:               # is the action applicable here?
                nxt = frozenset((state - delete) | add)
                if nxt not in parent:      # skip states we have seen before
                    parent[nxt] = (state, name)
                    frontier.append(nxt)
    return None, len(parent)


# %%
# The "Sussman anomaly": C is on A, B is on the table. Goal: A on B on C.
start = {"on(C,A)", "ontable(A)", "ontable(B)", "clear(C)", "clear(B)"}
goal = {"on(A,B)", "on(B,C)"}

steps, states = plan(start, goal)
print(f"{len(ACTIONS)} ground actions, {states} states reached")
for i, step in enumerate(steps, 1):
    print(f"  {i}. {step}")

# %%
# Check the planner's answer by replaying it: apply each action to the state
# and print the facts that hold afterwards.
by_name = {name: (add, delete) for name, pre, add, delete in ACTIONS}
state = set(start)
for step in steps:
    add, delete = by_name[step]
    state = (state - delete) | add
    print(f"after {step}: {sorted(state)}")
print("goal reached:", goal <= state)

# %%
# Why "anomaly"? Try to reach the goals one at a time:
# achieving on(A,B) first (clear A, put A on B) must later be undone to put
# B on C; achieving on(B,C) first buries A under B and C. Neither sub-goal can
# simply be finished first -- the plan has to interleave them, which a search
# over whole states does naturally.
#
# Try: add a fourth block D (BLOCKS = ["A", "B", "C", "D"], with D on the table
# and clear) and the goal on(D,A). How many states are reached now? Planning
# problems grow exponentially in the number of objects, which is why real
# planners use heuristics (see the heuristic search chapter) to guide this search.
