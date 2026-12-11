# 벨만 방정식으로 계획하기: 작은 격자 세계를 정확히 풀기
# 세계의 규칙을 알면, 시행착오 없이도 모든 칸이 얼마나 좋은지 계산할 수 있습니다.
# 이것을 동적 프로그래밍이라고 합니다.
#   . . . +1        (0,3): 사과, 보상 +1, 에피소드 끝
#   . # . -1        (1,1): 벽;  (1,3): 폭탄, 보상 -1, 에피소드 끝
#   S . . .         (2,0)에서 출발; 나머지 이동은 보상 0
# 행동: 위, 아래, 왼쪽, 오른쪽. 벽이나 가장자리에 부딪히면 제자리.

# %%
H, W = 3, 4
WALL, GOAL, BOMB = (1, 1), (0, 3), (1, 3)
ACTIONS = {"^": (-1, 0), "v": (1, 0), "<": (0, -1), ">": (0, 1)}
STATES = [(r, c) for r in range(H) for c in range(W) if (r, c) != WALL]
GAMMA = 0.9     # 할인율: 한 걸음 뒤의 보상은 0.9배만큼의 가치


# 세계의 규칙: 칸 s에서 행동 a를 하면 칸 n으로 가고 보상 r을 받습니다.
def step(s, a):
    if s in (GOAL, BOMB):
        return s, 0.0                     # 에피소드가 끝났으니 더는 아무 일도 없음
    dr, dc = ACTIONS[a]
    n = (s[0] + dr, s[1] + dc)
    if not (0 <= n[0] < H and 0 <= n[1] < W) or n == WALL:
        n = s                             # 가장자리나 벽에 부딪힘
    reward = 1.0 if n == GOAL else -1.0 if n == BOMB else 0.0
    return n, reward


print("from (0,2) going >:", step((0, 2), ">"))
print("from (2,0) going <:", step((2, 0), "<"))


# 칸마다 가치를(원하면 화살표도 함께) 격자 모양으로 출력합니다.
def show(V, pi=None):
    lines = []
    for r in range(H):
        cells = []
        for c in range(W):
            s = (r, c)
            if s == WALL:
                cells.append("  ####  ")
            elif s == GOAL:
                cells.append("   +1   ")
            elif s == BOMB:
                cells.append("   -1   ")
            else:
                arrow = pi[s] if pi else " "
                cells.append(f" {arrow} {V[s]:.3f}")
        lines.append(" |".join(cells))
    return "\n".join(lines)


# %%
# 가치 반복: 모든 가치를 0에서 시작해, 모든 칸을 몇 번이고 다시 훑으며 각 가치를
# 가장 좋은 "보상 + 할인된 다음 가치"로 바꿉니다. 좋은 소식이 사과에서부터 퍼져
# 나가는 모습을 보세요.
V = {s: 0.0 for s in STATES}
for sweep in range(1, 100):
    biggest_change = 0.0
    for s in STATES:
        if s in (GOAL, BOMB):
            continue
        # 벨만 최적 방정식: V(s) = 모든 a 중 최대의 [ r + GAMMA * V(다음 칸) ]
        best = max(r + GAMMA * V[n] for n, r in (step(s, a) for a in ACTIONS))
        biggest_change = max(biggest_change, abs(best - V[s]))
        V[s] = best
    print(f"after sweep {sweep} (biggest change {biggest_change:.3f}):")
    print(show(V))
    if biggest_change < 1e-6:
        break
print(f"value iteration converged after {sweep} sweeps")


# %%
# 각 칸의 가장 좋은 행동: "보상 + 할인된 가치"가 가장 큰 행동.
def greedy_policy(V):
    pi = {}
    for s in STATES:
        if s in (GOAL, BOMB):
            continue
        pi[s] = max(ACTIONS, key=lambda a: step(s, a)[1] + GAMMA * V[step(s, a)[0]])
    return pi


pi_vi = greedy_policy(V)
print("values and best actions:")
print(show(V, pi_vi))


# %%
# 정책 반복: 엉터리 정책(늘 위로 가기)에서 출발해 다음을 번갈아 합니다.
#   1. 평가: 이 정책을 따르면 각 칸은 얼마나 좋은가?
#   2. 개선: 칸마다 가장 좋아 보이는 행동으로 바꾼다
# 정책이 더 이상 바뀌지 않을 때까지.
def policy_iteration():
    pi = {s: "^" for s in STATES if s not in (GOAL, BOMB)}
    for it in range(1, 100):
        V = {s: 0.0 for s in STATES}
        for _ in range(500):                      # 1. 평가 (값이 자리 잡을 때까지 반복)
            for s, a in pi.items():
                n, r = step(s, a)
                V[s] = r + GAMMA * V[n]
        new_pi = greedy_policy(V)                 # 2. 개선
        changed = sum(new_pi[s] != pi[s] for s in pi)
        print(f"improvement step {it}: {changed} squares changed their action")
        if changed == 0:
            return pi, V, it
        pi = new_pi


pi_pi, V_pi, its = policy_iteration()
print(f"policy iteration converged after {its} improvement steps; same policy: {pi_pi == pi_vi}")

# %%
# 해 보기: GAMMA를 0.5나 0.99로 바꿔 다시 실행하세요. 이제 몇 번 훑어야 하나요?
# 가치는 바뀌나요? 화살표는 바뀌나요?
