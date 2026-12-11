# 진리표와 함의를 손으로
# 명제 논리의 문장은 참(True)이거나 거짓(False)입니다. "모델"은 어느 기호가 참이고
# 어느 기호가 거짓인지를 정해 줍니다. 모든 경우를 적어 봅니다. 한 번은 까다로운
# 연결사 "이면"(implies)을 위해, 한 번은 전건 긍정(modus ponens)으로 결론을 증명하기 위해서입니다.

# %%
from itertools import product


# "p이면 q"는 약속입니다. p가 참인데 q가 거짓일 때만 약속이 깨져서 거짓입니다.
# 나머지는 모두 참입니다. p가 거짓일 때도 참인데, 약속한 것이 없기 때문입니다.
def implies(p, q):
    if p and not q:
        return False
    return True


# %%
# P => Q의 진리표를 "(not P) or Q"와 나란히 적습니다. product([True, False],
# repeat=2)는 P와 Q를 정하는 네 가지 방법을 모두 만들어 줍니다.
print(f"{'P':6} {'Q':6} {'P => Q':8} (not P) or Q")
same = True
for p, q in product([True, False], repeat=2):
    left = implies(p, q)
    right = (not p) or q
    same = same and (left == right)
    print(f"{str(p):6} {str(q):6} {str(left):8} {right}")
print("the two columns are identical:", same)

# %%
# 모든 모델을 나열해서 함의를 판정합니다. P = "비가 왔다", Q = "길이 젖었다"로 합니다.
# 지식 베이스는 "비가 왔다"와 "비가 왔다면 길이 젖는다"입니다.
# 모델 4개를 모두 나열하고, 지식 베이스 전체가 참인 것만 남긴 뒤,
# 그 모두에서 Q가 참인지 확인합니다.
models_of_kb = []
for p, q in product([True, False], repeat=2):
    kb_is_true = p and implies(p, q)
    print(f"P={p!s:5} Q={q!s:5}  KB true? {kb_is_true}")
    if kb_is_true:
        models_of_kb.append((p, q))

print("models where the KB is true:", models_of_kb)
print("Q is true in all of them, so the KB entails Q:", all(q for p, q in models_of_kb))

# %%
# 해 보기: kb_is_true에서 "p and"를 지워 KB가 "비가 왔다면 길이 젖는다"만 말하게
# 해 보세요. KB는 여전히 Q를 함의하나요? 말썽을 일으키는 모델은 어느 것인가요?
