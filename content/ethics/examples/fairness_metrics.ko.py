# 채용 모델의 공정성 측정
# 먼저 지원자 20명으로 세 가지 공정성을 손으로 재 봅니다. 그다음 편향이 들어 있는 더 큰
# 가상의 채용 데이터를 만들고, 서류 심사 모델을 학습시켜 같은 세 가지를 재고,
# 집단 사이를 같게 맞추려 하면 무슨 일이 생기는지 봅니다.
# (가상 데이터: 실제 사람이나 집단은 없습니다.)

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북이 아닌 곳에서 실행할 때 그림을 파일로 저장하도록 합니다
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# 손으로 하는 준비 운동: A 집단 10명과 B 집단 10명.
# 지원자 한 명은 (모델이 뽑았나?, 정말 적임자인가?) 짝으로 적습니다. 1 = 예, 0 = 아니오.
group_a = [(1, 1), (1, 1), (1, 1), (1, 0), (0, 1), (0, 1), (0, 0), (0, 0), (0, 0), (0, 0)]
group_b = [(1, 1), (1, 0), (0, 1), (0, 1), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)]

for name, people in [("A", group_a), ("B", group_b)]:
    n_people = len(people)
    n_selected = sum(s for s, q in people)
    n_qualified = sum(q for s, q in people)
    n_both = sum(s * q for s, q in people)  # 뽑히고 동시에 적임자인 사람 수
    print(f"group {name}: selection {n_selected}/{n_people} = {n_selected / n_people:.2f}, "
          f"opportunity {n_both}/{n_qualified} = {n_both / n_qualified:.2f}, "
          f"precision {n_both}/{n_selected} = {n_both / n_selected:.2f}")
    # 같은 사람 비율을 두 가지 방식으로 계산해 봅니다 (그래서 세 잣대가 서로 부딪힙니다):
    print(f"   selected-and-qualified share {n_both / n_people:.2f} = "
          f"selection {n_selected / n_people:.2f} x precision {n_both / n_selected:.2f} = "
          f"base rate {n_qualified / n_people:.2f} x opportunity {n_both / n_qualified:.2f}")

# %%
# 더 큰 가상 데이터: A(0)와 B(1) 두 집단의 지원자 20,000명.
rng = np.random.default_rng(0)
n = 20000
group = rng.integers(0, 2, n)  # 집단: 0 = A, 1 = B
# 실력(skill)은 우리가 뽑을 때 보고 싶은 것입니다. B 집단은 실력을 쌓을 기회가 적었다고 가정합니다.
skill = rng.normal(-0.4 * group, 1, n)
experience = np.clip(rng.normal(5 + skill, 2, n), 0, None)  # 경력 연수
test_score = skill + rng.normal(0, 0.8, n) - 0.3 * group  # B 집단에게 조금 불리한 시험
# 우편번호 지역: B 지원자는 대부분 지역 1에, A 지원자는 대부분 지역 0에 삽니다.
postcode = (rng.random(n) < np.where(group == 1, 0.85, 0.15)).astype(int)
qualified = (skill + rng.normal(0, 0.5, n) > 0.3).astype(int)  # "실제로 잘할 사람"
# 과거 채용 결정: 적임자는 채용됐지만 B 집단은 덜 채용됐습니다 (90% 대 55%).
hired = ((qualified == 1) & (rng.random(n) < np.where(group == 1, 0.55, 0.9))).astype(int)

print(f"historical hire rate: A {hired[group == 0].mean():.2f}, B {hired[group == 1].mean():.2f}")
print(f"truly qualified:      A {qualified[group == 0].mean():.2f}, B {qualified[group == 1].mean():.2f}")
print(f"postcode agrees with group for {np.mean(postcode == group):.0%} of applicants")

# 모델이 쓸 수 있는 열과, 학습용 60% / 시험용 40% 나누기.
X_full = np.column_stack([experience, test_score, postcode, group])
idx_tr, idx_te = train_test_split(np.arange(n), test_size=0.4, random_state=0)
g = group[idx_te]
q = qualified[idx_te]

# %%
# 결정 묶음(sel = 1이면 뽑힘)에 대해, 집단별로 세 가지 잣대를 잽니다.
# "적임자"를 기준으로 잽니다. 실제 회사는 이 값을 알 수 없습니다.
def rulers(sel):
    result = []
    for k in (0, 1):
        sel_k, q_k = sel[g == k], q[g == k]
        selection = sel_k.mean()  # 뽑힌 수 / 집단 전체
        opportunity = sel_k[q_k == 1].mean()  # 뽑힌 수 / 적임자 수
        precision = q_k[sel_k == 1].mean()  # 적임자 수 / 뽑힌 수
        result.append([selection, opportunity, precision])
    return result


def show(label, sel):
    a, b = rulers(sel)
    accuracy = (sel == q).mean()
    print(f"{label:33s} {a[0]:.2f} {b[0]:.2f}   {a[1]:.2f} {b[1]:.2f}   {a[2]:.2f} {b[2]:.2f}   {accuracy:.3f}")


def fit(X):
    # 과거 결정("hired")으로 학습한 뒤, 시험용 지원자에게 0~1 점수를 매깁니다.
    model = LogisticRegression(max_iter=1000).fit(X[idx_tr], hired[idx_tr])
    return model.predict_proba(X[idx_te])[:, 1]


# %%
# 모델 세 개를 학습합니다. 집단 열을 빼도 편향은 사라지지 않습니다.
# 우편번호가 거의 같은 정보를 담고 있기 때문입니다.
print(f"{'':33s} selection   opportunity precision   accuracy")
print(f"{'':33s} A    B      A    B      A    B")
p_full = fit(X_full)
show("with group attribute", (p_full >= 0.5).astype(int))
p_blind = fit(X_full[:, :3])  # 0~2번 열: 집단 열 없음
show("group attribute dropped", (p_blind >= 0.5).astype(int))
p_noproxy = fit(X_full[:, :2])  # 0~1번 열: 집단 열도 우편번호도 없음
show("group and postcode dropped", (p_noproxy >= 0.5).astype(int))

# %%
# 집단마다 따로 임곗값(기준 점수)을 주어 한 가지 잣대를 맞춰 봅니다.
thresholds = np.linspace(0.01, 0.99, 99)  # 0.01, 0.02, ..., 0.99


def pick_threshold(scores, gap):
    # 모든 임곗값을 시험해 보고, 목표와의 차이가 가장 작은 것을 고릅니다.
    gaps = [abs(gap(scores >= t)) for t in thresholds]
    return thresholds[int(np.argmin(gaps))]


plain = (p_blind >= 0.5).astype(int)
target_selection = plain.mean()  # 기본 모델의 전체 선발 비율
target_opportunity = plain[q == 1].mean()  # 기본 모델의 전체 기회 비율
sel_parity = np.zeros(len(g), dtype=int)
sel_opportunity = np.zeros(len(g), dtype=int)
for k in (0, 1):
    scores, q_k = p_blind[g == k], q[g == k]
    t1 = pick_threshold(scores, lambda s: s.mean() - target_selection)
    t2 = pick_threshold(scores, lambda s: s[q_k == 1].mean() - target_opportunity)
    sel_parity[g == k] = scores >= t1
    sel_opportunity[g == k] = scores >= t2
    print(f"group {'AB'[k]}: threshold {t1:.2f} for equal selection, {t2:.2f} for equal opportunity")
print()
show("plain model (threshold 0.50)", plain)
show("thresholds for equal selection", sel_parity)
show("thresholds for equal opportunity", sel_opportunity)

# %%
# 정책마다 A와 B의 세 잣대를 그립니다.
policies = [("plain model", plain), ("equal selection", sel_parity), ("equal opportunity", sel_opportunity)]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
x = np.arange(3)
for ax, (title, sel) in zip(axes, policies):
    a, b = rulers(sel)
    ax.bar(x - 0.2, a, 0.4, label="group A", color="tab:blue")
    ax.bar(x + 0.2, b, 0.4, label="group B", color="tab:orange")
    for i in range(3):
        ax.text(i - 0.2, a[i] + 0.02, f"{a[i]:.2f}", ha="center", fontsize=8)
        ax.text(i + 0.2, b[i] + 0.02, f"{b[i]:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, ["selection", "opportunity", "precision"])
    ax.set_ylim(0, 1)
    ax.set_title(title)
axes[0].legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig("fairness.png", dpi=100)  # script-only

# %%
# 해 보기: fit 안의 hired[idx_tr]를 "hired" 대신 "qualified"로 바꿔 학습해 보세요.
# 격차가 얼마나 사라지나요? 편향이 어디서 왔다는 뜻일까요?
