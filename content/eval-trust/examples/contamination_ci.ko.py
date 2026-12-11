# 벤치마크 오염과 신뢰구간
# 벤치마크 점수는 시험 문제가 학습 데이터에 없었고, 시험이 충분히 클 때에만
# 의미가 있습니다. 여기서는 두 역할을 모두 맡습니다. 문장제 벤치마크를 만들고,
# 그 4분의 1을 학습 데이터에 흘려 넣은 다음, (1) n-gram 중복으로 유출된 문제를
# 찾을 수 있는지, (2) 유출이 가상의 두 모델 점수를 어떻게 바꾸는지, (3) 수백
# 문제로 낸 점수가 실제로 얼마나 불확실한지 확인합니다.

# %%
import numpy as np

# 시드를 고정한 난수 생성기 하나. 그래서 실행할 때마다 같은 숫자가 나옵니다.
rng = np.random.default_rng(0)

# 간단한 문장제를 만들 재료.
names = ["Mina", "Joon", "Sara", "Leo", "Yuna", "Omar", "Hana", "Tom", "Ari", "Ben"]
things = ["apples", "books", "coins", "stamps", "pencils", "tickets", "cards", "shells"]
verbs = ["buys", "finds", "receives", "collects", "wins", "borrows"]


# make_question()은 무작위 문장제 하나를 만들어 정답과 함께 돌려줍니다.
def make_question():
    n, t, v = rng.choice(names), rng.choice(things), rng.choice(verbs)
    a, b = rng.integers(3, 60, size=2)
    day = rng.choice(["Monday", "Friday", "Sunday"])
    q = f"{n} has {a} {t} and {v} {b} more {t} on {day}. How many {t} does {n} have now?"
    return q, int(a + b)


# 학습용 문제 3,000개, 새 시험 문제 300개, 그리고 학습 데이터에서 그대로
# 베껴 온 시험 문제 100개. 이것이 "유출"입니다.
train = [make_question() for _ in range(3000)]
fresh = [make_question() for _ in range(300)]
leaked = [train[i] for i in rng.choice(len(train), 100, replace=False)]
benchmark = fresh + leaked
is_leaked_truth = np.array([False] * len(fresh) + [True] * len(leaked))   # 우리는 정답을 압니다. 실제 평가자는 모릅니다
print("a benchmark question:", benchmark[0][0], "->", benchmark[0][1])
print(f"benchmark: {len(benchmark)} questions ({is_leaked_truth.mean():.0%} copied from the training data)")

# %%
# n-gram은 연달아 나오는 단어 n개의 묶음입니다. n-gram을 많이 공유하는 두 글은
# 구절을 통째로 공유합니다. 한쪽이 다른 쪽을 베꼈을 수 있다는 신호입니다.
def ngrams(text, n=8):
    words = text.lower().split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


# 진짜 검사 전에 n = 3으로 작게 시범을 보입니다.
s1 = "the cat sat on the mat"
s2 = "a cat sat on the sofa"
g1, g2 = ngrams(s1, 3), ngrams(s2, 3)
print("3-grams of s1:  ", sorted(g1))
print("shared with s2: ", sorted(g1 & g2))
print(f"overlap of s1 with s2: {len(g1 & g2)} of {len(g1)} = {len(g1 & g2) / len(g1):.2f}")

# %%
# 진짜 검사: 벤치마크 문제마다, 그 8-gram 가운데 학습 데이터 어딘가에도
# 나오는 것의 비율을 잽니다.
train_grams = set()
for q, _ in train:
    train_grams |= ngrams(q)

overlap = np.array([len(ngrams(q) & train_grams) / max(1, len(ngrams(q))) for q, _ in benchmark])
flagged = overlap >= 0.8                       # 우리의 규칙: 80% 이상 겹치면 "오염"
caught = (flagged & is_leaked_truth).sum()
false_alarms = (flagged & ~is_leaked_truth).sum()
print(f"flagged as contaminated: {flagged.sum()}  (caught {caught} of {len(leaked)} leaked, {false_alarms} false alarms)")
print(f"mean 8-gram overlap: leaked {overlap[is_leaked_truth].mean():.2f}, fresh {overlap[~is_leaked_truth].mean():.2f}")

# %%
# 가상의 모델 두 개. 모델 A는 학습 데이터를 외웠습니다. 유출된 문제에서는
# 95% 확률로 답을 기억해 내고, 그 밖에는 62% 확률로 맞힙니다. 모델 B는
# 아무것도 외우지 않았고 66% 확률로 맞힙니다. 그러니 새 문제에서는 B가 더
# 나은 모델입니다.
train_answers = {q: a for q, a in train}


def model_a(q):
    if q in train_answers and rng.random() < 0.95:
        return True
    return rng.random() < 0.62


def model_b(q):
    return rng.random() < 0.66


# 문제마다 True/False 하나: 모델이 맞혔는가?
correct_a = np.array([model_a(q) for q, _ in benchmark])
correct_b = np.array([model_b(q) for q, _ in benchmark])
clean = ~flagged                               # 우리 검사가 표시하지 않은 문제들
print(f"clean questions: {clean.sum()}")
print(f"\n{'':10}{'all items':>16}{'clean items only':>20}")
print(f"{'model A':10}{correct_a.mean():>16.3f}{correct_a[clean].mean():>20.3f}")
print(f"{'model B':10}{correct_b.mean():>16.3f}{correct_b[clean].mean():>20.3f}")

# %%
# 부트스트랩. 문제를 복원 추출로 다시 뽑고(어떤 문제는 두 번, 어떤 문제는 한 번도
# 안 뽑힘), 새로 뽑은 문제로 모델을 채점하고, 이를 여러 번 되풀이합니다. 그
# 점수들이 퍼진 정도가, 어떤 문제가 우연히 시험에 들어갔느냐에 점수가 얼마나
# 좌우되는지를 보여 줍니다.
# 먼저 작은 시범: 5문제 중 3문제를 맞힌 모델.
tiny = np.array([1, 1, 0, 1, 0])
demo_rng = np.random.default_rng(42)
for k in range(5):
    pick = demo_rng.integers(0, 5, size=5)     # 위치 5개를 뽑습니다. 같은 위치가 또 나와도 됩니다
    print(f"  resample {k + 1}: questions {pick.tolist()} -> score {tiny[pick].mean():.1f}")

# %%
# 이제 진짜로: 모델마다 깨끗한 문제를 5,000번 다시 뽑습니다.
def bootstrap_ci(correct, reps=5000):
    idx = rng.integers(0, len(correct), size=(reps, len(correct)))   # 무작위 위치로 된 행 reps개
    scores = correct[idx].mean(axis=1)                               # 행마다 점수 하나
    return np.percentile(scores, [2.5, 97.5])                        # 점수들의 가운데 95%


for name, c in [("model A, clean", correct_a[clean]), ("model B, clean", correct_b[clean])]:
    lo, hi = bootstrap_ci(c)
    print(f"{name}: {c.mean():.3f}  95% CI [{lo:.3f}, {hi:.3f}]")

# 같은 폭을 공식으로도 구할 수 있습니다: 표준오차 = sqrt(p * (1 - p) / n).
# 95% 구간은 양쪽으로 표준오차의 약 1.96배만큼 뻗습니다.
for name, c in [("model A, clean", correct_a[clean]), ("model B, clean", correct_b[clean])]:
    p, n = c.mean(), len(c)
    se = np.sqrt(p * (1 - p) / n)
    print(f"{name}: formula: standard error {se:.3f} -> 95% CI [{p - 1.96 * se:.3f}, {p + 1.96 * se:.3f}]")

# %%
# 두 모델 비교하기: 문제를 한 번 다시 뽑고, 그 똑같은 문제로 두 모델을 모두
# 채점합니다(대응 부트스트랩). B 빼기 A를 봅니다.
ca, cb = correct_a[clean], correct_b[clean]
idx = rng.integers(0, len(ca), size=(5000, len(ca)))
diffs = cb[idx].mean(axis=1) - ca[idx].mean(axis=1)
lo, hi = np.percentile(diffs, [2.5, 97.5])
print(f"B minus A on clean items: {cb.mean() - ca.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
print(f"B ahead in {np.mean(diffs > 0):.0%} of the 5,000 resamples")

# %%
# 전체 벤치마크에서는 모델 A가 더 좋아 보입니다. 시험의 4분의 1을 미리 봤기
# 때문일 뿐입니다. 깨끗한 문제에서는 순위가 뒤집힙니다. 하지만 문제가 약 300개뿐이라
# 차이의 구간이 0을 포함하므로, 정직한 보고는 "믿을 만한 차이가 없다"입니다.
# 새 문제도 학습 데이터와 같은 틀로 만들어져 8-gram의 약 절반을 공유합니다.
# 그래서 중복 검사에는 임곗값이 필요하고, 거짓 경보도 조금 생깁니다.
# 해 보기: 임곗값 0.8을 0.5와 0.95로 바꿔 보세요. 그다음 새 문제를 300개 대신
# 3,000개 만들어 보세요. 이제 B 빼기 A의 구간은 얼마나 넓은가요?
