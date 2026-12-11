# 미니맥스와 알파-베타: 완벽한 틱택토
# X는 점수를 높이려 하고, O는 낮추려 합니다. 끝난 게임의 점수는
# +1(X 승), -1(O 승), 0(무승부)입니다. 미니맥스는 두 사람 모두 완벽하게 둔다고
# 가정합니다. 알파-베타는 결정을 바꿀 수 없는 가지를 건너뛰면서도
# 정확히 같은 답을 냅니다.

# %%
import math

# 판은 칸마다 글자 하나씩, 9글자짜리 문자열입니다. 칸 번호는 이렇습니다:
#   0 | 1 | 2
#   3 | 4 | 5
#   6 | 7 | 8
# 이기는 줄 8개: 가로 3줄, 세로 3줄, 대각선 2줄.
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6),
         (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


# 한 줄에 셋을 놓은 사람이 있으면 "X" 또는 "O", 없으면 None.
def winner(board):
    for a, b, c in LINES:
        if board[a] != " " and board[a] == board[b] == board[c]:
            return board[a]
    return None


# 끝난 게임의 점수. 아직 끝나지 않았으면 None.
def terminal_score(board):
    w = winner(board)
    if w == "X":
        return 1
    if w == "O":
        return -1
    if " " not in board:
        return 0                             # 판이 꽉 찼는데 이긴 사람이 없음: 무승부
    return None


# 빈칸, 즉 둘 수 있는 수.
def moves(board):
    return [i for i, cell in enumerate(board) if cell == " "]


# i번 칸에 `player`를 적은 새 판.
def play(board, i, player):
    return board[:i] + player + board[i + 1:]


# 호출될 때마다 1씩 늘리는 계수기. 탐색이 일을 얼마나 하는지 잽니다.
counter = {"nodes": 0}


# %%
# 미니맥스: 모든 수를 시도하고, 그 수를 둔 뒤의 판의 가치를 묻고(같은 함수가
# 자기 자신을 부릅니다), 둘 차례인 사람에게 가장 좋은 가치를 고릅니다.
def minimax(board, player):
    counter["nodes"] += 1
    score = terminal_score(board)
    if score is not None:
        return score
    nxt = "O" if player == "X" else "X"
    values = [minimax(play(board, i, player), nxt) for i in moves(board)]
    return max(values) if player == "X" else min(values)


# 알파-베타: 같은 아이디어에 숫자 두 개를 트리 아래로 들고 내려갑니다.
# alpha = X가 이미 확보한 가장 좋은 가치, beta = O가 이미 확보한 가장 좋은 가치.
# alpha >= beta가 되면 두 사람 모두 게임을 이 판까지 오게 두지 않을 것이므로
# 여기 남은 수는 건너뜁니다.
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
                break                        # O는 게임이 여기까지 오게 두지 않음
        return value
    value = math.inf
    for i in moves(board):
        value = min(value, alphabeta(play(board, i, player), nxt, alpha, beta))
        beta = min(beta, value)
        if alpha >= beta:
            break                            # X는 게임이 여기까지 오게 두지 않음
    return value


# %%
# 빈 판에서 시작해 게임 전체를 두 방법으로 탐색합니다.
empty = " " * 9
for name, search in [("minimax", minimax), ("alpha-beta", alphabeta)]:
    counter["nodes"] = 0
    value = search(empty, "X")
    print(f"{name:10} value of the empty board = {value:+d}   nodes visited = {counter['nodes']:,}")


# %%
# 가장 좋은 수는 두고 난 뒤의 판의 가치가 가장 좋은 수입니다.
def best_move(board, player):
    nxt = "O" if player == "X" else "X"
    scored = [(alphabeta(play(board, i, player), nxt), i) for i in moves(board)]
    return (max if player == "X" else min)(scored)[1]


# 판을 세 줄로 출력합니다.
def show(board):
    return "\n".join(" " + " | ".join(board[r:r + 3]) for r in (0, 3, 6))


# 완벽한 수끼리의 대결:
board, player = empty, "X"
while terminal_score(board) is None:
    board = play(board, best_move(board, player), player)
    player = "O" if player == "X" else "X"
print(show(board))
print("result:", {1: "X wins", -1: "O wins", 0: "draw"}[terminal_score(board)])

# %%
# 빈 판의 가치는 0입니다: 둘 다 완벽하게 두면 틱택토는 언제나 무승부로 끝납니다.
# 알파-베타는 훨씬 적은 판을 방문하고도 같은 답에 도달하며, 좋은 수를 먼저
# 시도하면 더 많이 건너뛸 수 있습니다. 체스는 도달 가능한 국면이 약 10^40개라서,
# 실제 프로그램은 정해진 깊이에서 멈추고 그곳의 판을 평가 함수(휴리스틱의
# 일종)로 채점합니다.

# %%
# 해 보기: moves()가 칸을 4, 0, 2, 6, 8, 1, 3, 5, 7 순서(가운데, 모서리, 변)로,
# 빈칸만 골라 돌려주게 바꿔 보세요. 이제 알파-베타는 노드를 몇 개 방문하나요?
# 순서가 왜 중요할까요?
