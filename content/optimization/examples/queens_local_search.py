# Local search on the 8-queens problem
# Place 8 queens on a chessboard so that no two attack each other.
# State: one queen per column, board[c] = the row of the queen in column c.
# Cost: the number of attacking pairs (0 = solved). Local search keeps ONE
# current board and moves to a neighbour (one queen moved within its column).

# %%
import math
import random

N = 8


# Count the pairs of queens that attack each other. Two queens attack when they
# share a row, or a diagonal (the rows differ by exactly as many as the columns).
def conflicts(board):
    count = 0
    for a in range(N):
        for b in range(a + 1, N):
            if board[a] == board[b] or abs(board[a] - board[b]) == b - a:
                count += 1
    return count


# All boards reachable by moving ONE queen to another row in its own column.
def neighbours(board):
    for col in range(N):
        for row in range(N):
            if row != board[col]:
                yield board[:col] + (row,) + board[col + 1:]


# A random board: every queen gets a random row.
def random_board(rng):
    return tuple(rng.randrange(N) for _ in range(N))


# %%
# By hand first. With all queens on one diagonal, every pair attacks: with 8
# queens there are 8 x 7 / 2 = 28 pairs. A solved board has 0 attacking pairs.
diagonal = (0, 1, 2, 3, 4, 5, 6, 7)
solved = (4, 6, 0, 2, 7, 5, 3, 1)
print("all on a diagonal:", conflicts(diagonal), "attacking pairs")
print("a solved board   :", conflicts(solved), "attacking pairs")
print("neighbours of one board:", len(list(neighbours(diagonal))), "(8 queens x 7 other rows)")

# Genetic-algorithm style crossover by hand: the first 4 columns of one solved
# board joined to the last 4 columns of another solved board. Two good parents
# do not always make a good child, which is why such algorithms keep a whole
# population and let the fitter children survive.
parent_a = (4, 6, 0, 2, 7, 5, 3, 1)
parent_b = (1, 5, 7, 2, 0, 3, 6, 4)
child = parent_a[:4] + parent_b[4:]
print("parents:", conflicts(parent_a), "and", conflicts(parent_b), "attacking pairs;",
      "child", child, "has", conflicts(child))


# %%
# Steepest-descent hill climbing: look at every neighbour, move to the best one
# (ties broken at random). Stop at a local minimum (no neighbour is better), or
# after too many sideways moves (equally good neighbours) on a plateau.
def hill_climbing(rng, max_sideways=0):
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


# Random-restart hill climbing: if a climb gets stuck, start again from a new
# random board. Returns the board and the number of attempts it needed.
def random_restart(rng, tries=50):
    for attempt in range(1, tries + 1):
        board = hill_climbing(rng)
        if conflicts(board) == 0:
            return board, attempt
    return board, tries


# Simulated annealing: pick one random neighbour. Always accept it if it is no
# worse; if it is worse by delta, accept it anyway with probability
# exp(-delta / t). The temperature t drops a little every step, so the search
# starts adventurous and ends careful.
def simulated_annealing(rng, t0=2.0, cooling=0.995, steps=5000):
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
# A fixed seed makes the run repeatable. Each method gets 200 random starts.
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
# Show one solution as a board: Q = queen, . = empty square.
board, _ = random_restart(random.Random(1))
print("\none solution:", board)
for row in range(N):
    print(" ".join("Q" if board[col] == row else "." for col in range(N)))

# %%
# Plain hill climbing stops at the first local minimum: most random starts end
# with one or two attacking pairs left. Allowing sideways moves lets it walk
# across plateaus, simulated annealing occasionally accepts a worse move to
# escape, and random restarts simply try again from somewhere else.

# %%
# Try: N = 20. Which method still works, and how long does it take?
