# 블록 세계를 위한 STRIPS 계획기
# 상태는 참인 사실들의 집합입니다. 행동에는 전제 조건(성립해야 하는 사실), 추가 목록
# (참으로 만드는 사실), 삭제 목록(거짓으로 만드는 사실)이 있습니다. 계획기는 시작
# 상태에서 앞으로 너비 우선으로 탐색해서, 결과에 목표 사실이 모두 들어 있게 되는
# 행동의 순서를 찾습니다.

# %%
from collections import deque
from itertools import permutations

# deque는 큐입니다. 한쪽 끝에 넣고 다른 쪽에서 꺼냅니다. permutations(리스트, 2)는
# 서로 다른 항목의 모든 순서 있는 짝을 줍니다. 예: (A, B), (A, C), (B, A), ...
BLOCKS = ["A", "B", "C"]


# %%
# 이 블록들로 할 수 있는 모든 행동을 적어 둡니다. 각 행동은 손으로 한 예제처럼
# (이름, 전제 조건, 추가 목록, 삭제 목록)입니다. f-문자열(f로 시작하는 글자)은
# 블록 이름을 사실 속에 채워 넣습니다.
def make_actions(blocks):
    actions = []
    for x, y in permutations(blocks, 2):
        # x를 탁자에서 y 위로 옮기기
        actions.append((f"stack({x},{y})",
                        {f"clear({x})", f"clear({y})", f"ontable({x})"},
                        {f"on({x},{y})"},
                        {f"clear({y})", f"ontable({x})"}))
        # x를 y 위에서 탁자로 내리기
        actions.append((f"unstack({x},{y})",
                        {f"clear({x})", f"on({x},{y})"},
                        {f"ontable({x})", f"clear({y})"},
                        {f"on({x},{y})"}))
    for x, y, z in permutations(blocks, 3):
        # x를 y 위에서 z 위로 바로 옮기기
        actions.append((f"move({x},{y},{z})",
                        {f"clear({x})", f"clear({z})", f"on({x},{y})"},
                        {f"on({x},{z})", f"clear({y})"},
                        {f"on({x},{y})", f"clear({z})"}))
    return actions


ACTIONS = make_actions(BLOCKS)


# %%
# 상태에 대한 너비 우선 탐색. frontier는 아직 탐색하지 않은 상태들의 큐입니다.
# "parent"는 도달한 모든 상태에 대해 어떤 상태에서 어떤 행동으로 왔는지 기억합니다.
# 마지막에 이것으로 계획을 거꾸로 읽습니다.
def plan(start, goal):
    start = frozenset(start)               # 사전의 열쇠로 쓸 수 있는 집합
    frontier = deque([start])
    parent = {start: None}
    while frontier:
        state = frontier.popleft()         # 가장 오래 기다린 상태를 꺼냄
        if goal <= state:                  # 목표 사실이 모두 성립: 끝
            steps = []
            while parent[state] is not None:
                state, name = parent[state]
                steps.append(name)
            return steps[::-1], len(parent)    # [::-1]은 리스트를 뒤집음
        for name, pre, add, delete in ACTIONS:
            if pre <= state:               # 여기서 이 행동을 할 수 있는가?
                nxt = frozenset((state - delete) | add)
                if nxt not in parent:      # 이미 본 상태는 건너뜀
                    parent[nxt] = (state, name)
                    frontier.append(nxt)
    return None, len(parent)


# %%
# "서스먼 변칙": C는 A 위에, B는 탁자 위에 있습니다. 목표: A를 B 위에, B를 C 위에.
start = {"on(C,A)", "ontable(A)", "ontable(B)", "clear(C)", "clear(B)"}
goal = {"on(A,B)", "on(B,C)"}

steps, states = plan(start, goal)
print(f"{len(ACTIONS)} ground actions, {states} states reached")
for i, step in enumerate(steps, 1):
    print(f"  {i}. {step}")

# %%
# 계획기의 답을 다시 실행해서 확인합니다. 상태에 행동을 하나씩 적용하고, 그 뒤에
# 성립하는 사실을 출력합니다.
by_name = {name: (add, delete) for name, pre, add, delete in ACTIONS}
state = set(start)
for step in steps:
    add, delete = by_name[step]
    state = (state - delete) | add
    print(f"after {step}: {sorted(state)}")
print("goal reached:", goal <= state)

# %%
# 왜 "변칙"일까요? 목표를 하나씩 달성해 보세요. on(A,B)를 먼저 달성하면(A 위를
# 비우고 A를 B 위에 놓기) B를 C 위에 놓으려고 나중에 그것을 되돌려야 합니다.
# on(B,C)를 먼저 달성하면 A가 B와 C 밑에 묻힙니다. 어느 부분 목표도 그냥 먼저
# 끝낼 수 없습니다. 계획이 둘을 엇갈려 처리해야 하는데, 상태 전체를 탐색하면
# 이것이 자연스럽게 됩니다.
#
# 해 보기: 네 번째 블록 D를 추가하고(BLOCKS = ["A", "B", "C", "D"], D는 탁자 위에
# 놓이고 위가 비어 있음) 목표를 on(D,A)로 해 보세요. 이제 상태를 몇 개나
# 만나나요? 계획 문제는 객체 수에 따라 지수적으로 커집니다. 그래서 실제 계획기는
# 휴리스틱(휴리스틱 탐색 장 참고)으로 이 탐색을 이끕니다.
