# A STRIPS planner for the blocks world
# A state is a set of true facts. An action has PRECONDITIONS (facts that must
# hold), an ADD list (facts it makes true) and a DELETE list (facts it makes
# false). The planner searches forward from the start state, breadth-first,
# for a sequence of actions whose result contains every goal fact.

# %%
from collections import deque
from itertools import permutations

BLOCKS = ["A", "B", "C"]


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


def plan(start, goal):
    start = frozenset(start)
    frontier = deque([start])
    parent = {start: None}
    while frontier:
        state = frontier.popleft()
        if goal <= state:                              # every goal fact holds
            steps = []
            while parent[state] is not None:
                state, name = parent[state]
                steps.append(name)
            return steps[::-1], len(parent)
        for name, pre, add, delete in ACTIONS:
            if pre <= state:                           # applicable?
                nxt = frozenset((state - delete) | add)
                if nxt not in parent:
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
# Why "anomaly"? Try to reach the goals one at a time:
# achieving on(A,B) first (clear A, put A on B) must later be undone to put
# B on C; achieving on(B,C) first buries A under B and C. Neither sub-goal can
# simply be finished first -- the plan has to interleave them, which a search
# over whole states does naturally.
#
# Try: add a fourth block D and the goal on(D,A). How many states are
# reached now? Planning problems grow exponentially in the number of objects,
# which is why real planners use heuristics (Chapter 7) to guide this search.
