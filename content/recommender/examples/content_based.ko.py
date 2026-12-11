# 콘텐츠 기반 추천: "좋아한 것과 비슷한 것"
# 강의마다 숫자 몇 개(특징 벡터)로 설명하고, 학생이 좋아한 강의들로 취향 프로필을 만든 뒤,
# 프로필과 같은 방향을 가리키는 벡터를 가진, 아직 안 들은 강의를 추천합니다(코사인 유사도).

# %%
import numpy as np

# 강의마다 [기술적, 창의적, 수학 비중, 경영]을 0에서 1 사이 점수로 매깁니다.
courses = {
    "Python":        [0.9, 0.2, 0.4, 0.0],
    "Databases":     [0.8, 0.0, 0.3, 0.3],
    "AI":            [0.9, 0.3, 0.9, 0.0],
    "Robotics":      [0.8, 0.5, 0.6, 0.0],
    "Design":        [0.1, 1.0, 0.0, 0.2],
    "Marketing":     [0.0, 0.5, 0.1, 1.0],
    "Statistics":    [0.4, 0.0, 1.0, 0.1],
}
names = list(courses)
features = np.array([courses[n] for n in names])


# 코사인 유사도: 내적을 두 벡터의 길이로 나눈 값입니다. 길이와 상관없이 두 벡터가 같은
# 방향이면 1, 직각이면 0입니다.
def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# %%
# 한 학생이 Python과 Robotics를 좋아했습니다. 취향 프로필은 좋아한 강의 벡터들의 평균입니다
# (모두 더해서 개수로 나눕니다).
liked = ["Python", "Robotics"]
profile = np.mean([courses[n] for n in liked], axis=0)
print("taste profile [technical, creative, maths, business]:", profile.round(2).tolist())

# %%
# 학생이 아직 보지 않은 모든 강의를 프로필과의 유사도로 점수 매깁니다.
print("\nrecommendations (cosine similarity to the profile):")
scores = {n: cosine(profile, np.array(courses[n])) for n in names if n not in liked}
for n, s in sorted(scores.items(), key=lambda pair: pair[1], reverse=True):
    print(f"  {n:11} {s:.3f}")

# %%
# 새 항목은 콜드 스타트 문제가 없습니다. 아무도 평가하지 않은 강의라도 특징만 있으면
# 곧바로 추천할 수 있습니다.
new_course = np.array([0.85, 0.4, 0.8, 0.0])        # 예: "Deep Learning"
print(f"\nnew course 'Deep Learning' (no ratings yet): {cosine(profile, new_course):.3f}")

# 하지만 이 목록은 "비슷한 것만" 나옵니다. 이 학생이 좋아할 수도 있는 창의적이거나 경영
# 강의는 점수가 낮습니다. 콘텐츠 기반 시스템은 좀처럼 놀라움을 주지 못합니다.

# %%
# 해 보기: 학생이 "Design"도 좋아한다고 해 보세요. 프로필이 어떻게 바뀌고, Marketing이
# 목록에서 올라가나요? 그다음 직접 강의 하나를 만들어 넣어 보세요.
