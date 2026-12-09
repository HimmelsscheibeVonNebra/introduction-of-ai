# The 8-puzzle as a search problem
# Slide tiles into the blank (0) until the board reads 1..8 in order.
# State = a tuple of 9 numbers. Actions = move the blank up/down/left/right.
# Breadth-first search finds the shortest solution -- but look at how many
# states it has to touch to get there.

# %%
from collections import deque

GOAL = (1, 2, 3,
        4, 5, 6,
        7, 8, 0)

MOVES = {"up": -3, "down": 3, "left": -1, "right": 1}


def successors(state):
    i = state.index(0)
    row, col = divmod(i, 3)
    for name, delta in MOVES.items():
        if (name == "up" and row == 0) or (name == "down" and row == 2):
            continue
        if (name == "left" and col == 0) or (name == "right" and col == 2):
            continue
        j = i + delta
        board = list(state)
        board[i], board[j] = board[j], board[i]
        yield name, tuple(board)


def bfs(start):
    frontier = deque([start])
    parent = {start: None}
    while frontier:
        state = frontier.popleft()
        if state == GOAL:
            moves = []
            while parent[state] is not None:
                state, move = parent[state]
                moves.append(move)
            return moves[::-1], len(parent)
        for move, child in successors(state):
            if child not in parent:
                parent[child] = (state, move)
                frontier.append(child)
    return None, len(parent)


def show(state):
    return "\n".join(" ".join(str(t) if t else "_" for t in state[r:r + 3]) for r in (0, 3, 6))


# %%
for start in [(1, 2, 3, 4, 5, 6, 0, 7, 8),
              (1, 2, 3, 4, 0, 6, 7, 5, 8),
              (8, 1, 3, 4, 0, 2, 7, 6, 5),
              (8, 6, 7, 2, 5, 4, 3, 0, 1)]:
    moves, reached = bfs(start)
    print(show(start))
    if moves is None:
        print(f"no solution; searched all {reached} reachable states\n")
    else:
        print(f"solution: {len(moves)} moves, {reached} states reached")
        print("  " + " ".join(moves[:12]) + (" ..." if len(moves) > 12 else ""))
        print()

# %%
# How big is the state space? 9! = 362,880 boards, but only half of them can
# reach the goal (a parity argument), so 181,440 states are reachable.
# The last start above needs 31 moves -- the hardest case -- and BFS touches
# essentially every reachable state to prove that no shorter solution exists.
# Try a start with two tiles swapped, e.g. (2, 1, 3, 4, 5, 6, 7, 8, 0).
