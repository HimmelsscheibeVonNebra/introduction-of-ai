# Searching a tiny map step by step
# Six places joined by one-way roads. We watch the frontier (the list of places
# waiting to be visited) change after every step, once for breadth-first search
# and once for depth-first search. The only difference is which place we take next.

# %%
# The map as a dictionary: each place lists the places you can walk to from it.
ROADS = {
    "S": ["B", "A"],
    "A": ["C"],
    "B": ["G"],
    "C": ["D", "A"],     # C has a road back to A: a loop!
    "D": ["G"],
    "G": [],
}
START = "S"
GOAL = "G"


# %%
# One search loop. take_newest decides the strategy:
#   False -> take the OLDEST place waiting (a queue)  = breadth-first search
#   True  -> take the NEWEST place waiting (a stack)  = depth-first search
def search(take_newest):
    frontier = [START]               # places generated but not visited yet
    parent = {START: None}           # who we came from; also "places already seen"
    step = 0
    while frontier:
        place = frontier.pop(-1 if take_newest else 0)
        step = step + 1
        print(f"step {step}: visit {place}")
        if place == GOAL:
            # Walk backwards from the goal through the parents to get the path.
            path = [place]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])
            path.reverse()
            return path
        for nxt in ROADS[place]:
            if nxt not in parent:    # skip places we have already seen (the loop)
                parent[nxt] = place
                frontier.append(nxt)
        print(f"        frontier is now {frontier}")


# %%
# Breadth-first search: the oldest waiting place goes first.
print("Breadth-first search")
bfs_path = search(take_newest=False)
print("path found:", " -> ".join(bfs_path), f"({len(bfs_path) - 1} roads)")

# %%
# Depth-first search: the newest waiting place goes first.
print("Depth-first search")
dfs_path = search(take_newest=True)
print("path found:", " -> ".join(dfs_path), f"({len(dfs_path) - 1} roads)")

# %%
# Try: swap the order of the roads in ROADS["S"] to ["A", "B"]. Which search
# changes its answer, and which does not? Then delete the check
# `if nxt not in parent` and run depth-first search again (be ready to
# stop it: it may never finish).
