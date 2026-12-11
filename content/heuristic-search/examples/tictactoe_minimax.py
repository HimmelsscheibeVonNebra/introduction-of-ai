# Minimax and alpha-beta: perfect tic-tac-toe
# X tries to make the score high, O tries to make it low. A finished game
# scores +1 (X wins), -1 (O wins) or 0 (draw). Minimax assumes both players play
# perfectly. Alpha-beta gives exactly the same answers while skipping branches
# that cannot change the decision.

# %%
import math

# The board is a string of 9 characters, one per square, numbered like this:
#   0 | 1 | 2
#   3 | 4 | 5
#   6 | 7 | 8
# The 8 lines that win: 3 rows, 3 columns, 2 diagonals.
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6),
         (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


# "X" or "O" if that player has three in a line, otherwise None.
def winner(board):
    for a, b, c in LINES:
        if board[a] != " " and board[a] == board[b] == board[c]:
            return board[a]
    return None


# The score of a finished game, or None if the game is not over yet.
def terminal_score(board):
    w = winner(board)
    if w == "X":
        return 1
    if w == "O":
        return -1
    if " " not in board:
        return 0                             # board full, nobody won: a draw
    return None


# The empty squares, i.e. the legal moves.
def moves(board):
    return [i for i, cell in enumerate(board) if cell == " "]


# A new board with `player` written into square i.
def play(board, i, player):
    return board[:i] + player + board[i + 1:]


# A counter we increase in every call, to measure how much work a search does.
counter = {"nodes": 0}


# %%
# Minimax: try every move, ask for the value of the board after it (the same
# function calls itself), then take the best value for the player to move.
def minimax(board, player):
    counter["nodes"] += 1
    score = terminal_score(board)
    if score is not None:
        return score
    nxt = "O" if player == "X" else "X"
    values = [minimax(play(board, i, player), nxt) for i in moves(board)]
    return max(values) if player == "X" else min(values)


# Alpha-beta: the same idea, carrying two numbers down the tree.
# alpha = the best value X is already sure of, beta = the best value O is sure of.
# When alpha >= beta, the players would never let the game reach this board,
# so the remaining moves here are skipped.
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
# Search the whole game from the empty board with both methods.
empty = " " * 9
for name, search in [("minimax", minimax), ("alpha-beta", alphabeta)]:
    counter["nodes"] = 0
    value = search(empty, "X")
    print(f"{name:10} value of the empty board = {value:+d}   nodes visited = {counter['nodes']:,}")


# %%
# The best move is the one whose resulting board has the best value.
def best_move(board, player):
    nxt = "O" if player == "X" else "X"
    scored = [(alphabeta(play(board, i, player), nxt), i) for i in moves(board)]
    return (max if player == "X" else min)(scored)[1]


# Print the board as three rows.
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
# The empty board is worth 0: with perfect play, tic-tac-toe always ends in a
# draw. Alpha-beta reaches the same answer while visiting far fewer boards, and
# trying good moves first would skip even more. Chess has about 10^40 reachable
# positions, so real programs also stop at a fixed depth and score the boards
# there with an evaluation function, which is a heuristic.

# %%
# Try: make moves() return the squares in the order 4, 0, 2, 6, 8, 1, 3, 5, 7
# (centre, corners, edges), keeping only the empty ones. How many nodes does
# alpha-beta visit now? Why does the order matter?
