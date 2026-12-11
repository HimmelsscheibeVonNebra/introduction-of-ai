# 탐색 문제로서의 8-퍼즐
# 타일을 빈칸(0으로 표시)으로 밀어 판이 1부터 8까지 순서대로 되게 만듭니다.
# 상태 = 숫자 9개의 튜플. 행동 = 빈칸을 위, 아래, 왼쪽, 오른쪽으로 옮기기.
# 너비 우선 탐색은 가장 짧은 해를 찾지만, 거기까지 가는 데 몇 개의 상태를
# 건드려야 하는지 눈여겨보세요.

# %%
from collections import deque
import math

# 목표 판을 행 순서로 읽으면:  1 2 3 / 4 5 6 / 7 8 _
GOAL = (1, 2, 3,
        4, 5, 6,
        7, 8, 0)

# 빈칸이 한 칸 움직이면 길이 9짜리 목록에서의 위치가 아래 값만큼 바뀝니다:
# 위 = -3 (목록에서 3칸 앞), 아래 = +3, 왼쪽 = -1, 오른쪽 = +1.
MOVES = {"up": -3, "down": 3, "left": -1, "right": 1}


# 한 번의 이동으로 갈 수 있는 모든 판을 (이동 이름, 새 판) 쌍으로 돌려줍니다.
def successors(state):
    i = state.index(0)                       # 빈칸이 있는 위치, 0~8
    row, col = divmod(i, 3)                  # 예: 7 -> 2행 1열
    for name, delta in MOVES.items():
        # 빈칸이 판 밖으로 나가게 되는 이동은 건너뜁니다.
        if (name == "up" and row == 0) or (name == "down" and row == 2):
            continue
        if (name == "left" and col == 0) or (name == "right" and col == 2):
            continue
        j = i + delta                        # 빈칸이 가게 될 칸
        board = list(state)
        board[i], board[j] = board[j], board[i]    # 빈칸과 그 칸의 타일을 맞바꿉니다
        yield name, tuple(board)


# `start`에서 시작하는 너비 우선 탐색. 이동 목록과, 그동안 도달한(한 번이라도
# 본) 판의 수를 돌려줍니다.
def bfs(start):
    frontier = deque([start])
    parent = {start: None}                   # 판 -> (그 전의 판, 사용한 이동)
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


# 판을 세 줄로 출력합니다. 빈칸은 _로 나타냅니다.
def show(state):
    return "\n".join(" ".join(str(t) if t else "_" for t in state[r:r + 3]) for r in (0, 3, 6))


# %%
# 먼저 손으로: 이 판에서 무엇을 할 수 있을까요? 빈칸이 가운데에 있어서
# 네 가지 이동이 모두 가능하고, 각각 다른 판이 나옵니다.
board = (1, 2, 3, 4, 0, 6, 7, 5, 8)
print(show(board))
for name, child in successors(board):
    print(f"\nafter '{name}':")
    print(show(child))

# %%
# 상태 공간은 얼마나 클까요? 타일 9개를 늘어놓는 방법은 9! = 362,880가지지만,
# 그중 절반만 목표에 닿을 수 있어서 도달 가능한 상태는 181,440개입니다.
print("9! =", f"{math.factorial(9):,}", "  half of it =", f"{math.factorial(9) // 2:,}")

# %%
# 판 네 개를 풉니다. 거의 다 맞춘 판부터 가장 어려운 판까지.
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
# 마지막 판은 가장 어려운 경우인 31수가 필요하고, BFS는 더 짧은 해가 없음을
# 확인하려고 도달 가능한 거의 모든 상태를 건드립니다.
# 해 보기: 타일 두 개를 맞바꾼 판, 예를 들어 (2, 1, 3, 4, 5, 6, 7, 8, 0)을 넣어
# 보세요. BFS는 무엇이라고 알려 주고, 포기하기까지 몇 개의 상태를 뒤지나요?
