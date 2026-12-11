# 협업 필터링: "당신과 비슷한 사람들은 이것도 좋아했어요"
# 학생 여덟 명이 강의 여덟 개에 1에서 5까지 점수를 매겼습니다(0 = 듣지 않음). 없는 점수를
# 비슷한 사용자들의 점수로(사용자 기반) 또는 그 사용자가 비슷한 항목에 준 점수로(항목 기반)
# 예측합니다. 강의 자체에 대한 정보는 쓰지 않고 점수의 패턴만 씁니다.

# %%
import numpy as np

courses = ["Python", "Databases", "AI", "Deep Learning", "Robotics", "Design", "Marketing", "Statistics"]
students = ["Mina", "Joon", "Sara", "Leo", "Yuna", "Omar", "Hana", "Tom"]
# 학생마다 한 행, 강의마다 한 열입니다. 0은 "아직 듣지 않음"입니다.
R = np.array([
    #Py  DB  AI  DL  Rob Des Mkt Stat
    [5,  4,  5,  0,  4,  1,  0,  4],   # Mina
    [4,  5,  4,  5,  0,  0,  1,  5],   # Joon
    [5,  0,  5,  5,  5,  1,  1,  0],   # Sara
    [1,  2,  0,  1,  1,  5,  5,  2],   # Leo
    [0,  1,  1,  0,  2,  5,  4,  1],   # Yuna
    [2,  1,  2,  1,  0,  4,  5,  0],   # Omar
    [4,  4,  0,  4,  4,  2,  0,  4],   # Hana
    [1,  0,  2,  2,  1,  4,  0,  2],   # Tom
], dtype=float)
rated = R > 0     # 점수가 있는 곳은 True


# 두 점수 목록의 코사인 유사도입니다. 둘 다 점수를 준 강의만 씁니다.
def cosine(a, b, mask):
    a, b = a[mask], b[mask]
    if len(a) == 0:
        return 0.0
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# 학생마다 자기 평균 점수를 뺍니다. 후하게 주는 사람의 4점과 짜게 주는 사람의 4점을
# 같은 의견으로 취급하지 않기 위해서입니다.
def centred(R):
    means = np.array([R[u, rated[u]].mean() for u in range(len(R))])
    return np.where(rated, R - means[:, None], 0.0), means


# %%
# 손으로: Mina는 아직 듣지 않은 "Deep Learning"에 몇 점을 줄까요?
# 1단계: Mina의 평균 점수를 구합니다.
C, means = centred(R)
mina = students.index("Mina")
dl = courses.index("Deep Learning")
print(f"Mina's average rating: {means[mina]:.2f}")

# 2단계: Deep Learning에 점수를 준 학생마다 Mina와 얼마나 비슷한지 봅니다.
print("\nstudent   similarity to Mina   their rating of DL, relative to their own average")
for v, name in enumerate(students):
    if v != mina and rated[v, dl]:
        s = cosine(C[mina], C[v], rated[mina] & rated[v])
        print(f"{name:8}  {s:18.2f}   {C[v, dl]:+.2f}")

# %%
# 3단계: 가장 비슷한 학생 세 명의 상대 점수를 가중 평균하고(더 비슷한 학생일수록 더 크게
# 반영), 그 값을 Mina 자신의 평균에 더합니다.
def predict_user_based(u, i, k=3):
    C, means = centred(R)
    # 강의 i에 점수를 준 다른 모든 학생의 (유사도, 학생) 쌍
    sims = [(cosine(C[u], C[v], rated[u] & rated[v]), v)
            for v in range(len(R)) if v != u and rated[v, i]]
    top = sorted(sims, reverse=True)[:k]          # 가장 비슷한 k명만 남깁니다
    num = sum(s * C[v, i] for s, v in top)        # 유사도 x 상대 점수
    den = sum(abs(s) for s, _ in top)             # 유사도의 합
    return means[u] + (num / den if den else 0.0), top


u, i = students.index("Mina"), courses.index("Deep Learning")
pred, neighbours = predict_user_based(u, i)
print(f"Predicted rating of {students[u]} for {courses[i]}: {pred:.2f}")
print("  most similar students who took it:",
      [(students[v], round(s, 2)) for s, v in neighbours])


# %%
# 같은 생각을 뒤집어서, 학생 대신 강의를 비교합니다. 다른 학생들이 Deep Learning과 비슷하게
# 평가한 강의에 Mina 본인이 준 점수로 Deep Learning 점수를 예측합니다.
def predict_item_based(u, i, k=3):
    C, means = centred(R)
    sims = [(cosine(C[:, i], C[:, j], rated[:, i] & rated[:, j]), j)
            for j in range(R.shape[1]) if j != i and rated[u, j]]
    top = sorted(sims, reverse=True)[:k]
    num = sum(s * C[u, j] for s, j in top)
    den = sum(abs(s) for s, _ in top)
    return means[u] + (num / den if den else 0.0), top


pred, similar = predict_item_based(u, i)
print(f"\nItem-based prediction for {students[u]} / {courses[i]}: {pred:.2f}")
print("  courses most similar to it:", [(courses[j], round(s, 2)) for s, j in similar])

# %%
# 추천: 학생이 듣지 않은 모든 강의의 점수를 예측하고 순서대로 늘어놓습니다.
for name in ["Mina", "Yuna", "Tom"]:
    u = students.index(name)
    preds = [(predict_user_based(u, i)[0], courses[i]) for i in range(len(courses)) if not rated[u, i]]
    print(f"\nfor {name}: " + ", ".join(f"{c} ({p:.1f})" for p, c in sorted(preds, reverse=True)))

# %%
# 해 보기: 직접 아홉 번째 학생을 추가해 보세요(여덟 개 점수의 새 행, 안 들은 강의는 0).
# 가장 가까운 이웃은 누구이고 무엇이 추천되나요? 그다음 점수가 하나도 없는 학생(0만 있는
# 행)을 넣어 보세요. 이것이 "콜드 스타트 문제"입니다. 이 방법은 왜 그 학생에 대해 아무것도
# 말하지 못할까요?
