# 비식별은 익명이 아니다
# "비식별" 데이터에는 이름이 없지만 우편번호, 출생 연도, 성별은 남아 있습니다.
# 공개 명단(회원 명부 같은 것)에는 같은 세 열과 함께 이름이 있습니다.
# 두 표를 이어 붙이면 사람이 다시 확인됩니다(재식별). 그다음 방어책 두 가지를 해 봅니다.
# k-익명성(모든 행이 다른 k-1개 행과 구별되지 않게 만들기)과
# 차등 프라이버시(개수만 답하되, 크기를 정해 둔 무작위 잡음을 섞기)입니다.
# 여기 나오는 사람은 모두 가상입니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북이 아닌 곳에서 실행할 때 그림을 파일로 저장하도록 합니다
import matplotlib.pyplot as plt
import numpy as np

# 손으로 하는 준비 운동: 이름 없이 공개된 표와, 이름이 있는 공개 명단.
# (우편번호, 출생 연도, 성별, 질환이 있는가?)
released = [(10012, 1990, "F", "yes"),
            (10012, 1990, "M", "no"),
            (10045, 1985, "F", "no"),
            (10045, 1985, "F", "yes"),
            (10078, 2001, "M", "no")]
directory = [("Kim", 10012, 1990, "F"), ("Lee", 10045, 1985, "F"), ("Park", 10078, 2001, "M")]

for name, pc, year, sx in directory:
    matches = [row[3] for row in released if row[:3] == (pc, year, sx)]
    if len(matches) == 1:
        print(f"{name}: exactly one matching row -> re-identified, condition = {matches[0]}")
    else:
        print(f"{name}: {len(matches)} matching rows -> not sure which one (conditions {matches})")

# %%
# 더 큰 가상 데이터: 5,000명.
rng = np.random.default_rng(0)
n = 5000
postcode = rng.integers(10000, 10200, n)  # 우편번호 지역 200개
birth_year = rng.integers(1950, 2006, n)
sex = rng.integers(0, 2, n)
condition = rng.random(n) < 0.08  # 민감한 열 (8%가 해당)

# %%
# 연결 공격: 공격자가 300명의 세 열 값을 알고 있습니다.
known = rng.choice(n, 300, replace=False)


def reidentify(pc, by, sx):
    # (우편번호, 연도, 성별) 조합마다 행이 몇 개인지 세고,
    # 알려진 사람 중 그 조합이 정확히 한 번만 나오는 사람 수를 셉니다.
    keys = list(zip(pc, by, sx))
    counts = {}
    for key in keys:
        counts[key] = counts.get(key, 0) + 1
    hits = sum(counts[keys[i]] == 1 for i in known)
    return hits, counts


hits, counts = reidentify(postcode, birth_year, sex)
sizes = np.array([counts[key] for key in zip(postcode, birth_year, sex)])
print(f"released rows unique on (postcode, birth year, sex): {np.mean(sizes == 1):.0%}")
print(f"attacker re-identifies {hits} of 300 known people ({hits / 300:.0%}) and learns their condition")

# %%
# 일반화로 만드는 k-익명성: 우편번호를 더 거칠게, 출생 연도 구간을 더 넓게.
print(f"{'generalisation':32s} {'smallest group':>14s} {'rows with k>=5':>16s} {'re-identified':>14s}")
for pc_digits, year_bin in [(0, 1), (0, 5), (1, 1), (1, 5), (1, 10)]:
    pc = postcode // 10 ** pc_digits  # // 10은 우편번호 10개를 한 지역으로 묶습니다
    by = birth_year // year_bin  # // 5는 출생 연도 5개를 한 구간으로 묶습니다
    hits, counts = reidentify(pc, by, sex)
    sizes = np.array([counts[key] for key in zip(pc, by, sex)])
    place = "exact postcode" if pc_digits == 0 else "10-postcode area"
    years = "exact year" if year_bin == 1 else f"{year_bin}-year bins"
    print(f"{place + ', ' + years:32s} {sizes.min():14d} {np.mean(sizes >= 5):16.0%} {hits:14d}")
print("(k-anonymity still fails if everyone in a group has the same condition, "
      "and coarser data answers fewer questions)")

# %%
# 차등 프라이버시: 개수만 공개하되, 크기가 1 / 엡실론인 라플라스 잡음을 더합니다.
# 한 사람은 개수를 최대 1만 바꾸므로, 그 정도 크기의 잡음이면 그 사람을 가릴 수 있습니다.
def dp_count(mask, epsilon, rng):
    return mask.sum() + rng.laplace(0, 1 / epsilon)


rng_dp = np.random.default_rng(1)
region = postcode // 10  # 지역 20개
true = np.array([condition[region == r].sum() for r in np.unique(region)])
print(f"query: number with the condition in each of 20 regions (true counts {true.min()}-{true.max()})")
print(f"{'epsilon':>7s} {'mean abs error':>16s} {'relative error':>16s}")
for eps in [0.01, 0.1, 1.0, 10.0]:
    noisy = np.array([dp_count(condition & (region == r), eps, rng_dp) for r in np.unique(region)])
    err = np.abs(noisy - true)
    print(f"{eps:7.2f} {err.mean():16.1f} {np.mean(err / true):16.0%}")

# 한 사람이 있을 때와 없을 때의 개수를 비교해 왜 보호되는지 봅니다.
someone = known[condition[known]][0]  # 질환이 있는 알려진 사람 한 명
with_p = condition[region == region[someone]]
without = np.delete(condition, someone)[np.delete(region, someone) == region[someone]]
print(f"one person's effect on a count: {with_p.sum()} vs {without.sum()}; "
      f"with epsilon 1 the noise has standard deviation {np.sqrt(2):.1f}, so the two are hard to tell apart")
# 같은 질문을 다시 하면 예산을 더 씁니다: 엡실론 1짜리 답 100개는 엡실론 100을 씁니다.
avg = np.mean([dp_count(condition & (region == region.min()), 1.0, rng_dp) for _ in range(100)])
print(f"averaging 100 noisy answers (total epsilon 100) gives {avg:.1f} vs true {true[0]} -- the budget is gone")

# %%
# 그림: 진짜 개수가 22(내 정보가 데이터에 있음)일 때와 21(없음)일 때,
# 공개되는 답이 나올 확률은 각각 얼마일까요? 엡실론이 작을수록 두 곡선이 더 많이 겹칩니다.
xs = np.linspace(10, 33, 2301)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
for ax, eps in zip(axes, [0.1, 1.0, 10.0]):
    scale = 1 / eps
    with_you = np.exp(-np.abs(xs - 22) / scale) / (2 * scale)  # 22 주변의 라플라스 곡선
    without_you = np.exp(-np.abs(xs - 21) / scale) / (2 * scale)  # 21 주변의 라플라스 곡선
    biggest_ratio = np.max(with_you / without_you)
    print(f"epsilon {eps:4.1f}: an answer is at most {biggest_ratio:,.2f} times more likely "
          f"with you than without you (e^epsilon = {np.exp(eps):,.2f})")
    ax.plot(xs, with_you, color="tab:red", label="true count 22 (with you)")
    ax.plot(xs, without_you, color="tab:blue", linestyle="--", label="true count 21 (without you)")
    ax.set_ylim(bottom=0)
    ax.set_title(f"epsilon = {eps}")
    ax.set_xlabel("released answer")
axes[0].set_ylabel("how likely")
axes[0].legend(fontsize=7, loc="lower center")
fig.tight_layout()
fig.savefig("dp_noise.png", dpi=100)  # script-only

# %%
# 해 보기: 지역(20개) 대신 우편번호(200개)별로 개수를 공개해 보세요 (엡실론 1).
# 답이 아직 쓸모 있나요? 쓸모 있으려면 엡실론이 얼마여야 할까요?
