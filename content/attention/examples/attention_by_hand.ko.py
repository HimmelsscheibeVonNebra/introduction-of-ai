# 손으로 해 보는 어텐션: 부드러운 사전 조회
# 사전은 정확히 맞는 키로 값을 찾습니다. 어텐션은 대신 닮은 정도로 값을 찾습니다.
# 질문(query)을 모든 키와 비교하고, 점수를 합이 1인 가중치로 바꾼 뒤, 값들을 섞습니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np

# 보통의 Python 딕셔너리: 정확한 키 하나가 값 하나를 줍니다.
prices = {"apple": 3.0, "bread": 5.0, "milk": 2.0}
print("price of bread:", prices["bread"])
print("is 'bun' a key?", "bun" in prices)

# %%
# 부드러운 조회. 모든 키를 숫자 두 개 [구웠나?, 달콤한가?]로 설명합니다.
keys = np.array([[0.0, 1.0],     # apple: 굽지 않음, 달콤함
                 [1.0, 0.2],     # bread: 구움, 조금 달콤함
                 [0.0, 0.3]])    # milk: 굽지 않음, 약간 달콤함
values = np.array([3.0, 5.0, 2.0])
query = np.array([1.0, 0.6])     # "bun"(빵): 구웠고 꽤 달콤함

# 키마다 내적을 하나씩: 각 키가 질문과 얼마나 잘 맞는가?
scores = keys @ query
print("scores:", scores)

# %%
# 소프트맥스는 점수를 가중치로 바꿉니다. exp()로 모든 점수를 양수로 만들고,
# 합계로 나누어 가중치의 합이 1이 되게 합니다.
e = np.exp(scores)
weights = e / e.sum()
for name, s, ex, w in zip(prices, scores, e, weights):
    print(f"{name:6} score {s:.2f}   exp {ex:.3f}   weight {w:.3f}")
print("the weights add up to", round(float(weights.sum()), 3))

# 답은 값들의 가중 평균입니다. 대부분 bread이고 나머지가 조금 섞입니다.
answer = weights @ values
print(f"soft price of a bun = {answer:.2f}")

# %%
# 셀프 어텐션: 문장의 모든 단어가 다른 단어들에 대해 질문을 합니다.
words = ["Mina", "fed", "the", "cat", "because", "it", "was", "hungry"]
# 손으로 만든 특징: [사람, 동물, 행동, 대명사, 꾸미는 말, 작은 단어]
X = np.array([
    [1, 0, 0, 0, 0, 0],   # Mina
    [0, 0, 1, 0, 0, 0],   # fed
    [0, 0, 0, 0, 0, 1],   # the
    [0, 1, 0, 0, 0, 0],   # cat
    [0, 0, 0, 0, 0, 1],   # because
    [0, 0, 0, 1, 0, 0],   # it
    [0, 0, 1, 0, 0, 0],   # was
    [0, 0, 0, 0, 1, 0],   # hungry
], dtype=float)

# 각 종류의 단어는 무엇을 찾을까요? 행 = 질문하는 단어의 종류,
# 열 = 찾는 특징. 실제 모델은 이 행렬을 학습하지만, 여기서는 우리가 씁니다.
W_q = 4 * np.array([
    [0, 0, 1, 0, 0, 0],   # 사람은 행동을 찾는다 (내가 무엇을 했지?)
    [0, 0, 0, 0, 1, 0],   # 동물은 꾸미는 말을 찾는다
    [1, 0, 0, 0, 0, 0],   # 행동은 사람을 찾는다 (누가 했지?)
    [0, 1, 0, 0, 0, 0],   # 대명사는 동물을 찾는다 ("it"이 누구지?)
    [0, 0, 0, 1, 0, 0],   # 꾸미는 말은 대명사를 찾는다
    [0, 0, 0, 0, 0, 0],   # 작은 단어는 딱히 찾는 것이 없다
])
Q = X @ W_q   # 질의: 모든 단어의 질문
K = X         # 키: 모든 단어가 "나를 찾는 기준"으로 내놓는 것
V = X         # 값: 모든 단어가 넘겨주는 내용

# %%
# 같은 세 단계를 모든 단어에 한꺼번에: 점수, 소프트맥스, 가중 평균.
scores = Q @ K.T
weights = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)
output = weights @ V

print(" " * 9 + "".join(f"{w:>8}" for w in words))
for w, row in zip(words, weights):
    print(f"{w:>8} " + "".join(f"{x:8.2f}" for x in row))

i = words.index("it")
print("\n'it' before attention:", X[i])
print("'it' after attention :", output[i].round(2), "<- now mostly 'animal'")

# %%
# 가중치의 히트맵: 한 행이 질문하는 단어 하나, 밝을수록 어텐션이 큽니다.
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(weights, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(words)), words, rotation=45)
ax.set_yticks(range(len(words)), words)
ax.set_xlabel("attended to (keys)")
ax.set_ylabel("asking word (queries)")
for r in range(len(words)):
    for c in range(len(words)):
        ax.text(c, r, f"{weights[r, c]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if weights[r, c] > 0.5 else "black")
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("Attention weights in 'Mina fed the cat because it was hungry'")
fig.tight_layout()
fig.savefig("attention_by_hand.png", dpi=110)  # script-only

# %%
# 해 보기: W_q의 세기 4를 1로, 그다음 10으로 바꿔 보세요. "it"의 가중치는
# 어떻게 될까요? 그다음 대명사가 사람도 찾게 해 보세요(대명사 행의 첫 열에 1을
# 넣습니다). 이제 "it"은 누구에게 어텐션을 줄까요?
