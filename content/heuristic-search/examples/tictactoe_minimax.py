# Minimax and alpha-beta pruning: perfect tic-tac-toe
# X maximises the score, O minimises it. A finished game scores +1 (X wins),
# -1 (O wins) or 0 (draw). Minimax assumes both players play perfectly.
# Alpha-beta returns exactly the same values while skipping branches that
# cannot change the decision.

# %%
import math

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6),
         (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def winner(board):
    for a, b, c in LINES:
        if board[a] != " " and board[a] == board[b] == board[c]:
            return board[a]
    return None


def terminal_score(board):
    w = winner(board)
    if w == "X":
        return 1
    if w == "O":
        return -1
    if " " not in board:
        return 0
    return None                              # game not over


def moves(board):
    return [i for i, cell in enumerate(board) if cell == " "]


def play(board, i, player):
    return board[:i] + player + board[i + 1:]


counter = {"nodes": 0}


def minimax(board, player):
    counter["nodes"] += 1
    score = terminal_score(board)
    if score is not None:
        return score
    nxt = "O" if player == "X" else "X"
    values = [minimax(play(board, i, player), nxt) for i in moves(board)]
    return max(values) if player == "X" else min(values)


def alphabeta(board, player, alpha=-math.inf, beta=math.inf):
    counter["nodes"] += 1
    score = terminal_score(board)
    if score is not None:
        return score
    nxt = "O" if player == "X" else "X"
    if player == "X":
        value = -math.inf
        for i in moves(board):
            value = max(value, alphabeta(play(board, i, player), nxt, alpha, beta))
            alpha = max(alpha, value)
            if alpha >= beta:
                break                        # O will never let the game reach here
        return value
    value = math.inf
    for i in moves(board):
        value = min(value, alphabeta(play(board, i, player), nxt, alpha, beta))
        beta = min(beta, value)
        if alpha >= beta:
            break                            # X will never let the game reach here
    return value


# %%
empty = " " * 9
for name, search in [("minimax", minimax), ("alpha-beta", alphabeta)]:
    counter["nodes"] = 0
    value = search(empty, "X")
    print(f"{name:10} value of the empty board = {value:+d}   nodes visited = {counter['nodes']:,}")

# %%
def best_move(board, player):
    nxt = "O" if player == "X" else "X"
    scored = [(alphabeta(play(board, i, player), nxt), i) for i in moves(board)]
    return (max if player == "X" else min)(scored)[1]


def show(board):
    return "\n".join(" " + " | ".join(board[r:r + 3]) for r in (0, 3, 6))


# Perfect play against perfect play:
board, player = empty, "X"
while terminal_score(board) is None:
    board = play(board, best_move(board, player), player)
    player = "O" if player == "X" else "X"
print(show(board))
print("result:", {1: "X wins", -1: "O wins", 0: "draw"}[terminal_score(board)])

# %%
# The empty board is worth 0: with perfect play tic-tac-toe is always a draw.
# Alpha-beta reaches the same answer while visiting far fewer nodes, and
# examining good moves first would prune even more. Chess has about 10^40
# reachable positions, so real programs also cut the search off at a fixed
# depth and use an evaluation function -- a heuristic -- at the leaves.
