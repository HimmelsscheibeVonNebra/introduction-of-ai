# The 8-puzzle as a search problem
# Slide tiles into the blank (shown as 0) until the board reads 1..8 in order.
# State = a tuple of 9 numbers. Actions = slide the blank up, down, left or right.
# Breadth-first search finds the shortest solution, but look at how many
# states it has to touch to get there.

# %%
from collections import deque
import math

# The goal board, read row by row:  1 2 3 / 4 5 6 / 7 8 _
GOAL = (1, 2, 3,
        4, 5, 6,
        7, 8, 0)

# Moving the blank one square changes its position in the list of 9 by these amounts:
# up = 3 squares back in the list, down = 3 forward, left = 1 back, right = 1 forward.
MOVES = {"up": -3, "down": 3, "left": -1, "right": 1}


# All boards we can reach in one move, as pairs (move name, new board).
def successors(state):
    i = state.index(0)                       # where the blank is, 0..8
    row, col = divmod(i, 3)                  # e.g. 7 -> row 2, column 1
    for name, delta in MOVES.items():
        # Skip moves that would push the blank off the edge of the board.
        if (name == "up" and row == 0) or (name == "down" and row == 2):
            continue
        if (name == "left" and col == 0) or (name == "right" and col == 2):
            continue
        j = i + delta                        # the square the blank moves to
        board = list(state)
        board[i], board[j] = board[j], board[i]    # swap the blank with that tile
        yield name, tuple(board)


# Breadth-first search from `start`. Returns the list of moves and how many
# boards were reached (seen at least once) on the way.
def bfs(start):
    frontier = deque([start])
    parent = {start: None}                   # board -> (board before it, move used)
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


# Print a board as three rows, with _ for the blank.
def show(state):
    return "\n".join(" ".join(str(t) if t else "_" for t in state[r:r + 3]) for r in (0, 3, 6))


# %%
# By hand first: what can we do from this board? The blank is in the middle,
# so all four moves are legal and each one gives a different board.
board = (1, 2, 3, 4, 0, 6, 7, 5, 8)
print(show(board))
for name, child in successors(board):
    print(f"\nafter '{name}':")
    print(show(child))

# %%
# How big is the state space? There are 9! = 362,880 ways to arrange 9 tiles,
# but only half of them can ever reach the goal, so 181,440 states are reachable.
print("9! =", f"{math.factorial(9):,}", "  half of it =", f"{math.factorial(9) // 2:,}")

# %%
# Solve four boards, from nearly solved to the hardest possible one.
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
# The last board needs 31 moves, the hardest case, and BFS touches essentially
# every reachable state to prove that no shorter solution exists.
# Try: a board with two tiles swapped, such as (2, 1, 3, 4, 5, 6, 7, 8, 0).
# What does BFS report, and how many states does it search before giving up?
