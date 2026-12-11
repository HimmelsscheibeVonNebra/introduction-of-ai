# 단어를 벡터로
# 컴퓨터는 단어를 읽지 못하지만 숫자는 비교할 수 있습니다. 단어마다 숫자 몇 개
# ("특징")를 주면, 비슷한 단어는 비슷한 방향을 가리키게 됩니다.
# 실제 시스템은 글에서 특징 수백 개를 스스로 배우지만, 여기서는 4개를 손으로 적습니다.

# %%
import numpy as np

# 단어마다 손으로 만든 특징 4개:
#                    [왕족, 남성, 여성, 동물]
words = {
    "king":   np.array([0.9, 0.8, 0.1, 0.0]),
    "queen":  np.array([0.9, 0.1, 0.8, 0.0]),
    "man":    np.array([0.1, 0.9, 0.1, 0.0]),
    "woman":  np.array([0.1, 0.1, 0.9, 0.0]),
    "cat":    np.array([0.0, 0.3, 0.3, 0.9]),
}


def cosine(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))


# %%
# "king"은 다른 단어들과 얼마나 비슷할까?
for other in ["queen", "man", "woman", "cat"]:
    print(f"cos(king, {other:5}) = {cosine(words['king'], words[other]):.3f}")

# %%
# 벡터 산수: king에서 출발해 "남성"을 빼고 "여성"을 더합니다.
target = words["king"] - words["man"] + words["woman"]
print("king - man + woman =", target.round(2))

# 결과와 가장 가까운 단어는?
ranking = sorted(words, key=lambda w: -cosine(target, words[w]))
for w in ranking[:3]:
    print(f"  {w:6} {cosine(target, words[w]):.3f}")

# %%
# 해 보기: "prince"와 "princess"를 추가하거나, "young" 같은 다섯 번째 특징을 넣어 보세요.
