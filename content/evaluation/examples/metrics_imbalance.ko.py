# 정확도 98%가 쓸모없을 때
# 먼저 혼동 행렬의 네 가지 개수와 그것으로 만드는 평가 지표를 환자 20명으로 손으로
# 계산합니다. 그다음 양성이 2%뿐인 사기 탐지 같은 문제를 봅니다. 항상 "아니오"라고
# 답하는 모델은 정확도 98%를 받지만 하나도 잡지 못하고, 정밀도·재현율·F1·ROC-AUC가
# 진짜 상황을 알려 줍니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

# %%
# 손으로: 환자 20명. 1 = 실제로 아픔, 0 = 건강. 검사는 일부에게 "아픔"이라고 했습니다.
# 실제로 아픈 환자는 5명, 건강한 환자는 15명입니다.
actual = np.array([1] * 5 + [0] * 15)
predicted = np.array([1, 1, 1, 0, 0] + [1] + [0] * 14)

# 네 가지 결과를 셉니다.
tp = int(((predicted == 1) & (actual == 1)).sum())   # 아픈데 검사도 아픔이라고 함
fn = int(((predicted == 0) & (actual == 1)).sum())   # 아픈데 검사는 건강이라고 함 (놓침)
fp = int(((predicted == 1) & (actual == 0)).sum())   # 건강한데 검사는 아픔이라고 함 (오경보)
tn = int(((predicted == 0) & (actual == 0)).sum())   # 건강한데 검사도 건강이라고 함
print(f"TP {tp}  FN {fn}  FP {fp}  TN {tn}")

# 평가 지표는 이 네 개수로 만든 분수일 뿐입니다.
accuracy = (tp + tn) / 20
precision = tp / (tp + fp)      # 검사가 아프다고 한 환자 중 실제로 아픈 비율
recall = tp / (tp + fn)         # 실제로 아픈 환자 중 검사가 찾아낸 비율
f1 = 2 * precision * recall / (precision + recall)
print(f"accuracy {accuracy:.3f}   precision {precision:.3f}   recall {recall:.3f}   F1 {f1:.3f}")
print(f"always saying 'healthy' would score accuracy {15 / 20:.3f} and recall 0.000")

# %%
# ROC-AUC를 손으로: 아픈 환자 3명과 건강한 환자 4명에게 위험 점수를 줍니다. AUC는
# (아픈 환자, 건강한 환자) 짝 중에서 아픈 환자가 더 높은 점수를 받은 짝의 비율입니다.
ill_scores = [0.9, 0.8, 0.4]
healthy_scores = [0.7, 0.3, 0.2, 0.1]
wins = sum(1 for a in ill_scores for b in healthy_scores if a > b)
pairs = len(ill_scores) * len(healthy_scores)
print(f"\nill patient scored higher in {wins} of {pairs} pairs -> AUC {wins / pairs:.3f}")
check = roc_auc_score([1, 1, 1, 0, 0, 0, 0], ill_scores + healthy_scores)
print(f"scikit-learn's roc_auc_score agrees: {check:.3f}")

# %%
# 이제 불균형 문제입니다. 사례 20,000개 중 양성은 2%뿐입니다.
X, y = make_classification(n_samples=20_000, n_features=12, n_informative=5,
                           weights=[0.98], flip_y=0, class_sep=1.0, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
print(f"\npositives: {y_test.mean():.1%} of the test set ({y_test.sum()} cases)")


# 모든 지표를 한 줄에 출력하는 함수입니다. 모델끼리 비교하기 쉽습니다.
def report(name, y_true, y_pred, scores=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    auc = f"{roc_auc_score(y_true, scores):.3f}" if scores is not None else "  -  "
    print(f"{name:28} acc {accuracy_score(y_true, y_pred):.3f}  "
          f"prec {precision_score(y_true, y_pred, zero_division=0):.3f}  "
          f"rec {recall_score(y_true, y_pred):.3f}  F1 {f1_score(y_true, y_pred):.3f}  "
          f"AUC {auc}   TP {tp:3} FP {fp:4} FN {fn:3}")


# %%
# 모델 세 개. 첫째는 늘 "아니오"(가장 흔한 클래스)라고 답합니다.
always_no = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
report("always 'no'", y_test, always_no.predict(X_test))

# 로지스틱 회귀는 사례마다 0과 1 사이의 점수를 주고, 0.5 이상이면 "예"라고 답합니다.
model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
scores = model.predict_proba(X_test)[:, 1]
report("logistic regression @0.5", y_test, (scores >= 0.5).astype(int), scores)

# class_weight="balanced"는 학습할 때 드문 클래스를 놓치는 것을 더 크게 벌줍니다.
balanced = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X_train, y_train)
b_scores = balanced.predict_proba(X_test)[:, 1]
report("class-weighted @0.5", y_test, (b_scores >= 0.5).astype(int), b_scores)

# %%
# 임곗값을 옮기면 정밀도와 재현율이 맞바뀝니다. AUC는 변하지 않습니다. AUC는 점수가
# 양성을 음성보다 위에 얼마나 잘 줄 세우는지를 모든 임곗값에 대해 한꺼번에 재기 때문입니다.
print("\nthreshold sweep for the plain logistic regression:")
for t in [0.5, 0.3, 0.2, 0.1, 0.05]:
    report(f"  threshold {t}", y_test, (scores >= t).astype(int), scores)

# %%
# 어느 임곗값이 "옳은지"는 데이터가 아니라 비용에 달려 있습니다. 놓친 사기 하나의 비용이
# 오경보 확인 비용의 50배라면, 0.02부터 0.88까지 임곗값마다 비용을 더해 가장 싼 것을 고릅니다.
costs = {t: 50 * ((scores < t) & (y_test == 1)).sum() + ((scores >= t) & (y_test == 0)).sum()
         for t in np.arange(0.02, 0.9, 0.02)}
best = min(costs, key=costs.get)
print(f"\ncheapest threshold when a miss costs 50x a false alarm: {best:.2f} (total cost {costs[best]})")

# %%
# 임곗값에 따른 정밀도와 재현율, 그리고 비용 곡선을 그립니다.
grid = np.arange(0.02, 0.9, 0.02)
prec = [precision_score(y_test, (scores >= t).astype(int), zero_division=0) for t in grid]
rec = [recall_score(y_test, (scores >= t).astype(int)) for t in grid]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].plot(grid, prec, label="precision")
axes[0].plot(grid, rec, label="recall")
axes[0].set_xlabel("threshold")
axes[0].set_title("raising the threshold: precision up, recall down")
axes[0].legend()
axes[1].plot(grid, [costs[t] for t in grid], color="tab:red")
axes[1].axvline(best, color="gray", linestyle="--")
axes[1].set_xlabel("threshold")
axes[1].set_ylabel("total cost")
axes[1].set_title("cost when a miss costs 50 false alarms")
fig.tight_layout()
fig.savefig("metrics_imbalance.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# 해 보기: 놓침의 비용을 50에서 5로, 그다음 500으로 바꿔 보세요. 가장 싼 임곗값은 어디로
# 움직이고 왜 그럴까요? 그다음 F1이 가장 높은 임곗값도 구해 보세요.
