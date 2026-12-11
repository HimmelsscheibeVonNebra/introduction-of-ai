# 쌍별 선호로 만드는 보상 모델
# 사람은 완벽한 답을 쓰는 것보다 두 답 중 어느 쪽이 나은지 고르는 일을 훨씬 쉽게 합니다.
# 보상 모델은 "A가 B보다 낫다"는 선택 여러 개를 모아, 어떤 답에든 점수를 매기는 장치로
# 바꿉니다. 그다음 그 점수가 어떻게 속을 수 있는지 봅니다.

# %%
import numpy as np

# 시그모이드는 어떤 숫자든 0과 1 사이의 확률로 눌러 담습니다.
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# 브래들리–테리 모델의 생각: 두 보상의 차이가 클수록, 점수가 높은 답이
# 선택될 가능성도 더 확실해집니다.
for gap in [-2, -1, 0, 1, 2]:
    print(f"reward of A minus reward of B = {gap:+d} -> P(A preferred) = {sigmoid(gap):.2f}")

# %%
# 각 "답"을 숫자 네 개(특징)로 나타냅니다.
rng = np.random.default_rng(0)
FEATURES = ["correct", "helpful", "polite", "length"]

# 우리가 답에서 정말 원하는 것: 길이 자체는 아무 가치가 없습니다.
intended_w = np.array([3.0, 2.0, 0.5, 0.0])
# 평가자들이 실제로 점수를 주는 방식: 위와 같지만, 꼼꼼해 보이는 긴 답을 살짝
# 더 좋아합니다. 모델은 두 목록 중 어느 것도 보지 못합니다.
rater_w = np.array([3.0, 2.0, 0.5, 0.4])


def make_answers(n):
    return np.column_stack([
        rng.random(n) < 0.6,            # 정확성: 1(답의 60%) 또는 0
        rng.random(n),                  # 유용성: 0에서 1 사이
        rng.random(n),                  # 공손함: 0에서 1 사이
        rng.exponential(1.0, n),        # 길이: "백 단어" 단위
    ]).astype(float)


# 가상의 평가자가 무작위로 고른 두 답을 비교합니다. 실제 사람처럼 잡음이 있어서,
# 더 나은 답도 sigmoid(차이)의 확률로만 이깁니다.
def make_pairs(n):
    A = make_answers(n)
    B = make_answers(n)
    p_a = sigmoid((A - B) @ rater_w)
    a_wins = rng.random(n) < p_a
    return A, B, a_wins


A_tr, B_tr, y_tr = make_pairs(4000)
A_te, B_te, y_te = make_pairs(2000)
print(f"{len(y_tr)} training comparisons and {len(y_te)} held back for testing")
print(f"the raters' noisy choices agree with their own underlying preference "
      f"{np.mean((((A_te - B_te) @ rater_w) > 0) == y_te):.1%} of the time")

# %%
# 보상 모델 r(답) = w · 특징을 맞춥니다. 학습은 두 답의 "차이"에 대한
# 로지스틱 회귀이고, 경사하강법으로 합니다.
w = np.zeros(4)
D = A_tr - B_tr
y = y_tr.astype(float)
for step in range(2000):
    p = sigmoid(D @ w)                     # 예측한 P(A가 선택됨)
    w -= 0.1 * D.T @ (p - y) / len(y)      # 손실의 내리막으로 한 걸음

acc = np.mean(((A_te - B_te) @ w > 0) == y_te)
print(f"reward model agrees with the held-out choices {acc:.1%} of the time")
print("learned weights:", {f: round(float(v), 2) for f, v in zip(FEATURES, w)})
print("rater weights:  ", {f: float(v) for f, v in zip(FEATURES, rater_w)})

# %%
# 보상 해킹. 이 점수를 높이도록 학습하는 모델은 점수를 올리는 가장 값싼 방법을
# 찾습니다. 짧고 정확한 답과, 틀렸지만 아주 긴 답을 비교해 봅니다.
short_correct = np.array([1, 0.6, 0.5, 1.0])
long_wrong = np.array([0, 0.6, 0.5, 10.0])
for name, x in [("short, correct", short_correct), ("long, wrong   ", long_wrong)]:
    print(f"{name}: learned reward {x @ w:5.2f}   what we wanted {x @ intended_w:5.2f}")

# %%
# 보상 모델은 평가자들의 작은 길이 취향까지 충실하게 배웠고, 그 안에는 "어느 정도까지만"
# 이라는 제한이 어디에도 없습니다. 학습 데이터에서 멀리 벗어나면 대신 쓰는 점수와 진짜
# 목표가 갈라집니다. 이것이 굿하트의 법칙입니다. RLHF가 모델을 출발점 가까이에
# 묶어 두는 이유입니다.
# 해 보기: rater_w의 길이 가중치를 0으로 바꾸고 다시 실행한 뒤, 두 답을 다시 비교해 보세요.
