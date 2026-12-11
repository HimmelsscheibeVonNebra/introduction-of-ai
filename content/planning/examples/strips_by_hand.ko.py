# STRIPS 행동을 손으로
# 상태는 참인 사실들의 집합입니다. 행동에는 전제 조건(행동 전에 성립해야 하는 사실),
# 삭제 목록(거짓으로 만드는 사실), 추가 목록(참으로 만드는 사실)이 있습니다. 여기서는
# 탐색을 하지 않습니다. 계획의 행동들을 우리가 직접 하나씩 확인하고 적용하면서
# 사실의 집합이 어떻게 바뀌는지 지켜봅니다.

# %%
# 시작 상태: 블록 C가 블록 A 위에 있고, 블록 B는 탁자 위에 있습니다.
# 집합(set)은 순서도 중복도 없는 항목의 모음입니다. 여기서는 항목 하나가 글자로
# 쓴 사실 하나입니다.
start = {"on(C,A)", "ontable(A)", "ontable(B)", "clear(C)", "clear(B)"}
goal = {"on(A,B)", "on(B,C)"}          # A를 B 위에, B를 C 위에 놓고 싶습니다
print("start:", sorted(start))
print("goal: ", sorted(goal))

# %%
# 행동은 (이름, 전제 조건, 추가 목록, 삭제 목록)으로 씁니다.
# "unstack(C,A)": C를 A에서 들어 내려 탁자 위에 놓기.
unstack_C_A = ("unstack(C,A)",
               {"clear(C)", "on(C,A)"},        # 필요: C 위에 아무것도 없고, C가 A 위에 있음
               {"ontable(C)", "clear(A)"},     # 참이 됨: C가 탁자 위에, A 위가 비어 있음
               {"on(C,A)"})                    # 거짓이 됨: C는 더 이상 A 위에 없음
# "stack(B,C)": B를 탁자에서 C 위로 옮기기.
stack_B_C = ("stack(B,C)",
             {"clear(B)", "clear(C)", "ontable(B)"},
             {"on(B,C)"},
             {"clear(C)", "ontable(B)"})
# "stack(A,B)": A를 탁자에서 B 위로 옮기기.
stack_A_B = ("stack(A,B)",
             {"clear(A)", "clear(B)", "ontable(A)"},
             {"on(A,B)"},
             {"clear(B)", "ontable(A)"})

# %%
# 작은 도우미 함수 두 개. "pre <= state"는 이렇게 묻습니다: 전제 조건이 모두 상태에 들어 있는가?
def applicable(state, action):
    name, pre, add, delete = action
    return pre <= state


# 행동 적용: 먼저 삭제 목록을 빼고, 그다음 추가 목록을 더합니다.
# 언급되지 않은 것은 전부 그대로 남습니다 (일일이 적을 필요가 없습니다).
def apply_action(state, action):
    name, pre, add, delete = action
    return (state - delete) | add


# %%
# 첫 행동을 손으로: 전제 조건을 하나씩 확인합니다.
name, pre, add, delete = unstack_C_A
for fact in sorted(pre):
    print(f"precondition {fact}: {fact in start}")
after = apply_action(start, unstack_C_A)
print("after unstack(C,A):", sorted(after))

# %%
# 계획 전체를 실행하면서 매 단계의 전제 조건을 확인합니다.
state = start
for step in [unstack_C_A, stack_B_C, stack_A_B]:
    print(f"{step[0]}: preconditions hold = {applicable(state, step)}")
    state = apply_action(state, step)
    print("   facts now:", sorted(state))
print("goal reached:", goal <= state)

# %%
# 마지막 행동을 먼저 해 보면 어떻게 될까요? 집합의 뺄셈으로 어떤 전제 조건이
# 빠졌는지 알 수 있습니다.
name, pre, add, delete = stack_A_B
print("stack(A,B) at the start: applicable =", applicable(start, stack_A_B))
print("   missing preconditions:", sorted(pre - start))

# %%
# 해 보기: "unstack(B,C)"(B를 C에서 들어 탁자 위로 내리기)라는 행동을 전제 조건,
# 추가 목록, 삭제 목록과 함께 만들어서 계획의 가운데 단계를 되돌려 보세요.
# 상태가 정말 원래대로 돌아가려면 삭제 목록에 어떤 사실이 들어 있어야 할까요?
