# Local search on the 8-queens problem
# Place 8 queens on a chessboard so that no two attack each other.
# State: one queen per column, board[c] = its row. Cost: number of attacking
# pairs (0 = solved). Local search keeps ONE current state and moves to a
# neighbour (one queen moved within its column) -- no search tree at all.

# %%
import math
import random

N = 8


def conflicts(board):
    count = 0
    for a in range(N):
        for b in range(a + 1, N):
            if board[a] == board[b] or abs(board[a] - board[b]) == b - a:
                count += 1
    return count


def neighbours(board):
    for col in range(N):
        for row in range(N):
            if row != board[col]:
                yield board[:col] + (row,) + board[col + 1:]


def random_board(rng):
    return tuple(rng.randrange(N) for _ in range(N))


# %%
def hill_climbing(rng, max_sideways=0):
    """Steepest descent: move to the best neighbour (ties broken at random).
    Stops at a local minimum, or after too many sideways moves on a plateau."""
    board = random_board(rng)
    sideways = 0
    while conflicts(board) > 0:
        scored = [(conflicts(n), n) for n in neighbours(board)]
        best_cost = min(cost for cost, _ in scored)
        if best_cost > conflicts(board):
            break                                  # local minimum
        if best_cost == conflicts(board):
            if sideways >= max_sideways:
                break                              # stuck on a plateau
            sideways += 1
        else:
            sideways = 0
        board = rng.choice([n for cost, n in scored if cost == best_cost])
    return board


def random_restart(rng, tries=50):
    for attempt in range(1, tries + 1):
        board = hill_climbing(rng)
        if conflicts(board) == 0:
            return board, attempt
    return board, tries


def simulated_annealing(rng, t0=2.0, cooling=0.995, steps=5000):
    """Accept a worse move with probability exp(-delta / T); T slowly drops."""
    board = random_board(rng)
    t = t0
    for _ in range(steps):
        if conflicts(board) == 0:
            break
        col, row = rng.randrange(N), rng.randrange(N)
        candidate = board[:col] + (row,) + board[col + 1:]
        delta = conflicts(candidate) - conflicts(board)
        if delta <= 0 or rng.random() < math.exp(-delta / t):
            board = candidate
        t *= cooling
    return board


# %%
rng = random.Random(0)
trials = 200
plain = sum(conflicts(hill_climbing(rng)) == 0 for _ in range(trials))
side = sum(conflicts(hill_climbing(rng, max_sideways=100)) == 0 for _ in range(trials))
anneal = sum(conflicts(simulated_annealing(rng)) == 0 for _ in range(trials))
restarts = [random_restart(rng)[1] for _ in range(trials)]

print(f"hill climbing                 solved {plain / trials:5.0%} of {trials} random starts")
print(f"hill climbing + sideways      solved {side / trials:5.0%}")
print(f"simulated annealing           solved {anneal / trials:5.0%}")
print(f"random-restart hill climbing  solved 100%, needing {sum(restarts) / trials:.1f} restarts on average")

# %%
board, _ = random_restart(random.Random(1))
print("\none solution:", board)
for row in range(N):
    print(" ".join("Q" if board[col] == row else "." for col in range(N)))

# %%
# Plain hill climbing stops at the first local minimum: most random starts end
# with one or two attacking pairs left. Allowing sideways moves lets it walk
# across plateaus, simulated annealing occasionally accepts a worse move to
# escape, and random restarts simply try again from somewhere else.
# Try: N = 20. Which method still works, and how long does it take?
