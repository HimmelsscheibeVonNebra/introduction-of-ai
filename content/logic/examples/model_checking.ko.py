# 모델 검사로 함의 판정하기
# 지식 베이스(KB)가 문장 a를 함의한다는 것은, KB가 참인 모든 모델(기호마다 참/거짓을
# 정한 것)에서 a도 참이라는 뜻입니다. 기호가 n개이면 모델은 2^n개이므로
# 전부 확인해 보면 됩니다.
#
# 세계: 웜퍼스 동굴의 작은 한구석. 이웃한 칸에 구덩이가 있을 때, 그리고 그때만
# 칸에 바람이 붑니다. 에이전트는 [1,1]에 서서 바람이 없음을 느끼고, [2,1]로
# 움직여서 바람을 느낍니다. 구덩이는 어디에 있을까요?
#
#   [1,2] [2,2]
#   [1,1] [2,1] [3,1]

# %%
from itertools import product

# 기호들: P12는 "[1,2] 칸에 구덩이가 있다", B21은 "[2,1] 칸에 바람이 분다"는 뜻이고,
# 나머지도 같습니다. 기호 6개가 각각 참 또는 거짓입니다.
SYMBOLS = ["P12", "P22", "P21", "P31", "B11", "B21"]
print(len(SYMBOLS), "symbols, so", 2 ** len(SYMBOLS), "models in all")


# 지식 베이스를 함수로: 모델 m(기호에서 True/False로 가는 딕셔너리) 하나를 주면
# 그 모델에서 KB가 참인지 알려 줍니다.
def kb(m):
    rules = [
        m["B11"] == (m["P12"] or m["P21"]),            # B11 <=> (P12 or P21): 이웃에 구덩이가 있을 때, 그때만 바람이 분다
        m["B21"] == (m["P22"] or m["P31"]),            # B21 <=> (P22 or P31)  ([1,1]에 구덩이가 없음은 이미 압니다)
    ]
    percepts = [not m["B11"], m["B21"]]                # 관찰: [1,1]에는 바람이 없고, [2,1]에는 바람이 붑니다
    return all(rules) and all(percepts)


# KB가 문장을 함의할까요? 모든 모델을 시험합니다. KB가 참인데 문장이 거짓인 모델이
# 하나라도 있으면 답은 "아니오"입니다. KB의 모델 수도 함께 셉니다.
def entails(kb, sentence):
    models_of_kb = 0
    for values in product([True, False], repeat=len(SYMBOLS)):
        m = dict(zip(SYMBOLS, values))
        if kb(m):
            models_of_kb += 1
            if not sentence(m):
                return False, models_of_kb
    return True, models_of_kb


# %%
# 질문 다섯 개. 각각 모델을 받는 작은 함수로 썼습니다.
questions = {
    "no pit in [1,2]":          lambda m: not m["P12"],
    "no pit in [2,1]":          lambda m: not m["P21"],
    "pit in [2,2]":             lambda m: m["P22"],
    "no pit in [2,2]":          lambda m: not m["P22"],
    "pit in [2,2] or in [3,1]": lambda m: m["P22"] or m["P31"],
}
for text, sentence in questions.items():
    result, _ = entails(kb, sentence)
    print(f"KB entails '{text}'? {result}")

# %%
# KB의 모델을 나열합니다: 에이전트가 아는 바와 모순되지 않는 모든 세계.
print("\nmodels of the KB:")
count = 0
for values in product([True, False], repeat=len(SYMBOLS)):
    m = dict(zip(SYMBOLS, values))
    if kb(m):
        count += 1
        print("  " + "  ".join(f"{s}={'T' if m[s] else 'F'}" for s in SYMBOLS))
print(f"{count} of {2 ** len(SYMBOLS)} models remain")

# %%
# 모델이 세 개 남습니다. 세 모델 모두에서 [1,2]와 [2,1]은 안전하므로 에이전트는
# 그곳에 가도 됨을 "안다". "[2,2]에 구덩이"는 어떤 모델에서는 참이고 어떤 모델에서는
# 거짓입니다. 그 문장도 부정도 함의되지 않으므로 에이전트는 모릅니다.
# 확률 장에서는 바로 이런 불확실성에 숫자를 붙입니다.

# %%
# 해 보기: percepts의 두 번째 항목인 "[2,1]에 바람" 관찰을 지워 보세요. 모델이
# 몇 개 남고, KB는 여전히 "[1,2]에 구덩이 없음"을 함의하나요?
