# 8-퀸 문제의 지역 탐색
# 체스판에 퀸 8개를 서로 공격하지 못하게 놓습니다.
# 상태: 열마다 퀸 하나. board[c] = c열에 있는 퀸의 행.
# 비용: 서로 공격하는 퀸 쌍의 수(0이면 해결). 지역 탐색은 판 하나만 들고 있다가
# 이웃(퀸 하나를 자기 열 안에서 옮긴 판)으로 옮겨 갑니다.

# %%
import math
import random

N = 8


# 서로 공격하는 퀸 쌍의 수를 셉니다. 두 퀸은 같은 행에 있거나, 대각선에 있을 때
# (행의 차이가 열의 차이와 똑같을 때) 서로 공격합니다.
def conflicts(board):
    count = 0
    for a in range(N):
        for b in range(a + 1, N):
            if board[a] == board[b] or abs(board[a] - board[b]) == b - a:
                count += 1
    return count


# 퀸 하나를 자기 열 안의 다른 행으로 옮겨서 만들 수 있는 모든 판.
def neighbours(board):
    for col in range(N):
        for row in range(N):
            if row != board[col]:
                yield board[:col] + (row,) + board[col + 1:]


# 무작위 판: 퀸마다 무작위 행을 줍니다.
def random_board(rng):
    return tuple(rng.randrange(N) for _ in range(N))


# %%
# 먼저 손으로. 퀸이 모두 한 대각선 위에 있으면 모든 쌍이 서로 공격합니다.
# 퀸 8개의 쌍은 8 x 7 / 2 = 28개입니다. 해결된 판은 공격하는 쌍이 0개입니다.
diagonal = (0, 1, 2, 3, 4, 5, 6, 7)
solved = (4, 6, 0, 2, 7, 5, 3, 1)
print("all on a diagonal:", conflicts(diagonal), "attacking pairs")
print("a solved board   :", conflicts(solved), "attacking pairs")
print("neighbours of one board:", len(list(neighbours(diagonal))), "(8 queens x 7 other rows)")

# 유전 알고리즘식 교차(crossover)를 손으로: 해결된 판 하나의 앞 4열과 다른 해결된 판의
# 뒤 4열을 이어 붙입니다. 좋은 부모 둘이 항상 좋은 자식을 낳는 것은 아니므로, 이런
# 알고리즘은 개체 집단 전체를 들고 있다가 더 적합한 자식만 살아남게 합니다.
parent_a = (4, 6, 0, 2, 7, 5, 3, 1)
parent_b = (1, 5, 7, 2, 0, 3, 6, 4)
child = parent_a[:4] + parent_b[4:]
print("parents:", conflicts(parent_a), "and", conflicts(parent_b), "attacking pairs;",
      "child", child, "has", conflicts(child))


# %%
# 가장 가파른 길을 고르는 언덕 오르기: 이웃을 모두 보고 가장 좋은 쪽으로 옮겨 갑니다
# (동점이면 무작위로). 더 나은 이웃이 없는 지역 최솟값에서 멈추거나, 평지에서
# 옆걸음(똑같이 좋은 이웃으로 이동)을 너무 많이 했을 때 멈춥니다.
def hill_climbing(rng, max_sideways=0):
    board = random_board(rng)
    sideways = 0
    while conflicts(board) > 0:
        scored = [(conflicts(n), n) for n in neighbours(board)]
        best_cost = min(cost for cost, _ in scored)
        if best_cost > conflicts(board):
            break                                  # 지역 최솟값
        if best_cost == conflicts(board):
            if sideways >= max_sideways:
                break                              # 평지에 갇힘
            sideways += 1
        else:
            sideways = 0
        board = rng.choice([n for cost, n in scored if cost == best_cost])
    return board


# 무작위 재시작 언덕 오르기: 오르다 갇히면 새 무작위 판에서 다시 시작합니다.
# 판과, 필요했던 시도 횟수를 돌려줍니다.
def random_restart(rng, tries=50):
    for attempt in range(1, tries + 1):
        board = hill_climbing(rng)
        if conflicts(board) == 0:
            return board, attempt
    return board, tries


# 담금질 기법: 무작위 이웃 하나를 고릅니다. 나쁘지 않으면 항상 받아들이고,
# delta만큼 나쁘더라도 exp(-delta / t)의 확률로 받아들입니다. 온도 t가 한 걸음마다
# 조금씩 내려가므로, 처음에는 모험적이고 나중에는 신중해집니다.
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
# 시드를 고정하면 실행할 때마다 같은 결과가 나옵니다. 방법마다 무작위 출발 200번.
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
# 해 하나를 판으로 보여 줍니다: Q = 퀸, . = 빈 칸.
board, _ = random_restart(random.Random(1))
print("\none solution:", board)
for row in range(N):
    print(" ".join("Q" if board[col] == row else "." for col in range(N)))

# %%
# 기본 언덕 오르기는 처음 만난 지역 최솟값에서 멈춥니다. 대부분의 무작위 출발은
# 공격하는 쌍이 한두 개 남은 채 끝납니다. 옆걸음을 허용하면 평지를 건널 수 있고,
# 담금질 기법은 가끔 나쁜 이동을 받아들여 빠져나오며, 무작위 재시작은 그냥
# 다른 곳에서 다시 시도합니다.

# %%
# 해 보기: N = 20으로 바꿔 보세요. 어느 방법이 여전히 통하고, 얼마나 걸리나요?
